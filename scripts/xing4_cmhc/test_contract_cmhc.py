"""CPU-only contract tests. These do not stand in for a kernel invocation."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from build_bridge import check_signature, FWD, BACK, QUERY, LAUNCH, signature
from check_vendor import SYMBOLS, selection, symbols
from post_probe import operands, ROWS


class VendorTests(unittest.TestCase):
    def test_symbol_types(self):
        exported = [f"0000{i} T {name}" for i, name in enumerate(SYMBOLS)]
        self.assertEqual(set(symbols("\n".join(exported))), set(SYMBOLS))
        for i in range(4):
            for bad in ["", "U " + SYMBOLS[i], "0001 D " + SYMBOLS[i], exported[i]+"Extra"]:
                with self.assertRaises(ValueError):
                    symbols("\n".join(exported[:i] + [bad] + exported[i+1:]))

    def test_directory_precedence(self):
        with tempfile.TemporaryDirectory() as td:
            vendor = Path(td).resolve() / "customize_transformer"
            sub = vendor / "op_api/lib"
            sub.mkdir(parents=True)
            library = sub / "libcust_opapi.so"
            library.touch()
            env = dict(CMHC_VENDOR_DIR=str(vendor), ATK_CUSTOM_OPP_PATH=str(library),
                       LD_LIBRARY_PATH=os.pathsep.join([str(sub), td]),
                       ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([str(vendor), td]))
            self.assertEqual(selection(env), (vendor, library))
            for key in ("LD_LIBRARY_PATH", "ASCEND_CUSTOM_OPP_PATH", "ATK_CUSTOM_OPP_PATH"):
                with self.assertRaises(ValueError):
                    selection(dict(env, **{key: td}))

    def test_abi(self):
        # A type-only comparison would accept swapping two adjacent tensor pointers.
        args = ["const aclTensor *" + k for k in
                ("x","phi","alpha","bias","gammaOptional","permMats")]
        args += ["double normEps", "double hcEps"]
        args += ["aclTensor *"+k for k in ("hin","hPost","hRes","invRmsOptional","hMixOptional","hPreOptional","coeffOptional")]
        args += ["uint64_t *workspaceSize", "aclOpExecutor **executor"]
        def decl(parts):
            return "aclnnStatus aclnnMhcPreCmhcGetWorkspaceSize("+",\n".join(parts)+");"
        self.assertEqual(len(check_signature(decl(args))), 17)
        for i in range(16):
            swapped = args.copy()
            swapped[i],swapped[i+1] = args[i+1],args[i]
            with self.assertRaises(ValueError):
                check_signature(decl(swapped))
        for bad in (decl(args[:-1]), decl(args).replace("double", "float"), decl(args)*2):
            with self.assertRaises(ValueError):
                check_signature(bad)
        for fn in [FWD,BACK]:
            for suffix, spec in [("GetWorkspaceSize", QUERY[fn]), ("", LAUNCH)]:
                name = fn + suffix
                actual = [t + " " + k for t,k in spec]
                def check(parts):
                    return signature("aclnnStatus "+name+"("+",".join(parts)+");", name, spec)
                self.assertEqual(check(actual), [n.lower() for _,n in spec])
                for i in range(len(actual)):
                    other = actual.copy()
                    other[i] = "void **" + spec[i][1]
                    with self.assertRaises(ValueError):
                        check(other)
                    other = actual.copy()
                    other[i], other[i-1] = other[i-1], other[i]
                    with self.assertRaises(ValueError):
                        check(other)

    def test_toolkit_rejects_another_version(self):
        from pre_contract import toolkit
        with tempfile.TemporaryDirectory() as folder:
            for label in ["cann-9.2.0", "cann-9.2.2"]:
                home = Path(folder) / label
                home.mkdir()
                with self.assertRaises((ValueError,FileNotFoundError)):
                    toolkit(home)

    def test_shape_vectors(self):
        import numpy as np
        self.assertEqual(sum(ROWS)*28672, 7139328)
        for length in ROWS:
            x, r, h, p = operands(length)
            self.assertEqual(x.shape,(length,1,4,7168))
            self.assertFalse(np.array_equal(r,r.swapaxes(-1,-2)))
            for arr in (x,r,h,p):
                self.assertFalse((arr.view("u4") & 65535).any())

    def test_monitor_rejects_missed_calls(self):
        from unittest.mock import patch
        import importlib
        with patch.dict(os.environ, {"X4_MHC_MODE":"post-only"}):
            hc = importlib.import_module("cmhc_hooks")
            with patch.object(hc, "_POST", 8):
                self.assertEqual(hc.finish((0,0),range(4))["pre_calls"], 0)
                with self.assertRaises(ValueError):
                    hc.finish((0,1),range(4))
                with patch.object(hc, "FUSED", True):
                    with self.assertRaises(ValueError):
                        hc.finish((0,0),range(4))
            with patch.object(hc, "FUSED", True), patch.object(hc, "loaded", return_value=True):
                for n in (1,5,7,8,9,61):
                    with patch.object(hc, "_POST", 2*n), patch.object(hc, "_PRE", 2*n):
                        self.assertEqual(hc.finish((0,0),range(n))["pre_calls"], 2*n)
                        with self.assertRaises(ValueError):
                            hc.finish((0,0),range(n+1))
                with self.assertRaises(ValueError):
                    hc.finish((0,0),[])


    def test_empirical_output_gate(self):
        from copy import deepcopy
        from pre_contract import SIZES, layouts, validate, ROLES
        expected=dict(cann="mock-cpu-identity")
        cert=dict(identity=expected, stage="ms", same_side_ms=True, measured=True,
                  vendor_mapped=True, model_verified=False, ms_calls=4*len(SIZES),
                  layouts={str(n):layouts(n) for n in SIZES})
        self.assertTrue(validate(cert,expected,paired=False))
        with self.assertRaises(ValueError):
            validate(cert,expected,paired=True)
        with self.assertRaises(ValueError):
            validate(cert,{},paired=False)
        ready=dict(cert,stage="paired",sg_calls=4*len(SIZES),same_side_sg=True,
                   mismatched_outputs=0,passed=True,paired_outputs=len(SIZES)*2*len(ROLES))
        self.assertTrue(validate(ready,expected,paired=True))
        for key,bad in [("stage","ms"),("ms_calls",1),("sg_calls",0),("same_side_sg",False),
                        ("model_verified",True),("passed",False),("mismatched_outputs",1),
                        ("measured",False),("vendor_mapped",False),("paired_outputs",1)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate(dict(ready,**{key:bad}),expected,paired=True)
        for i in range(7):
            for prop,val in [("shape",[1]),("dtype","fp16"),("name","x")]:
                wrong=deepcopy(ready)
                wrong["layouts"]["48"][i][prop]=val
                with self.assertRaises(ValueError):
                    validate(wrong,expected,paired=True)
        wrong=deepcopy(ready)
        wrong["layouts"].pop("1")
        with self.assertRaises(ValueError):
            validate(wrong,expected,paired=True)
        with self.assertRaises(ValueError):
            layouts(49)

    def test_pre_vectors_and_layouts(self):
        import numpy as np
        from pre_probe import operands, layouts, SIZES
        self.assertTrue(set(ROWS) <= set(SIZES))
        for n in (1,32,48):
            a,b=operands(n,97),operands(n,100)
            for x,y in zip(a[:-1],b[:-1],strict=True):
                self.assertEqual(x.tobytes(),y.tobytes())
            self.assertFalse((a[0].view("u4")&65535).any())
            self.assertTrue(all(x.dtype==np.float32 for x in a+b))
            self.assertEqual([x.shape for x in a],[(n,1,4,7168),(32,28672),(3,),(32,),(24,4,4)])
            self.assertFalse(np.array_equal(a[-1],b[-1]))
            self.assertEqual(layouts(n)[3]["shape"],[n,1])
            self.assertEqual(layouts(n)[2]["shape"],[n,1,16])

    def test_bf16_transition_and_compression(self):
        from transition import round_to_bf16
        import numpy as np
        from compact_store import STORAGE
        import textwrap
        from types import SimpleNamespace
        values=np.asarray([0xbf768000,0xbf768001,0x3f808000,0x3f818000],"u4").view("f4")
        self.assertEqual(round_to_bf16(values).view("u4").tolist(),
                         [0xbf760000,0xbf770000,0x3f800000,0x3f820000])
        with self.assertRaises(ValueError):
            round_to_bf16(np.asarray([np.nan],np.float32))
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)/"sample.0000"
            data=dict(values=values,zero=np.zeros((0,),np.float32),
                      ids=np.array([1,127],np.int32), digest=np.arange(256,dtype=np.uint8))
            ctx=dict(self=SimpleNamespace(base=base,data=data),np=np,details={},
                     array_hash=lambda t:hashlib.sha256(np.ascontiguousarray(t)).hexdigest())
            exec(textwrap.dedent(STORAGE),ctx)
            self.assertEqual(ctx["details"]["storage"]["verified"],len(data))
            with self.assertRaises(FileExistsError):
                exec(textwrap.dedent(STORAGE),ctx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
