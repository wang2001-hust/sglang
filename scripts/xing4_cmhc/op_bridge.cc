// Small synchronous ACLNN bridge for validation. No weights or framework state
// are allocated here. Python owns every tensor until stream synchronization.
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_mhc_post.h>
#include <cstdint>
#include <type_traits>

#ifdef X4_ENABLE_CMHCPRE
# include <aclnn_mhc_pre_cmhc.h>
static_assert(std::is_same_v<decltype(&aclnnMhcPreCmhc), decltype(&aclnnMhcPost)>,
              "CMHC launch ABI changed");
#endif

extern "C" aclTensor* x4_tensor(void* data, int is_bf16, const int64_t* dims,
                                 const int64_t* steps, uint64_t ndim) {
    if (!data || !dims || !steps || !ndim || ndim > 4) return nullptr;
    // The bridge accepts only a dense contiguous view with positive dimensions.
    int64_t stride = 1;
    for (int64_t i = static_cast<int64_t>(ndim) - 1; i >= 0; --i) {
        if (dims[i] < 1 || (dims[i] > 1 && steps[i] != stride)
            || dims[i] > INT64_MAX / stride) return nullptr;
        stride *= dims[i];
    }
    return aclCreateTensor(dims, ndim, is_bf16 ? ACL_BF16 : ACL_FLOAT,
                           steps, 0, ACL_FORMAT_ND, dims, ndim, data);
}

extern "C" int x4_release(aclTensor* tensor) {
    return aclDestroyTensor(tensor);
}

extern "C" int x4_post_prepare(void* fn, aclTensor** tensors, uint64_t* bytes,
                                aclOpExecutor** executor) {
    if (!fn || !tensors || !bytes || !executor) return -1;
    auto query = reinterpret_cast<decltype(&aclnnMhcPostGetWorkspaceSize)>(fn);
    return query(tensors[0], tensors[1], tensors[2], tensors[3],
                 tensors[4], bytes, executor);
}

#ifdef X4_ENABLE_CMHCPRE
// The vendor header is compulsory. The parameter order is checked by the build
// script. ACLNN takes gamma before permMats, and normEps before hcEps.
extern "C" int x4_cmhc_prepare(void* fn, aclTensor** t, double hc_eps,
                               double norm_eps, uint64_t* bytes, aclOpExecutor** executor) {
    if (!fn || !t || !bytes || !executor) return -1;
    auto query = reinterpret_cast<decltype(&aclnnMhcPreCmhcGetWorkspaceSize)>(fn);
    return query(t[0], t[1], t[2], t[3], nullptr, t[4], norm_eps, hc_eps,
                 t[5], t[6], t[7], t[8], t[9], t[10], t[11], bytes, executor);
}
#endif

extern "C" int x4_execute(void* fn, void* data, uint64_t bytes, aclOpExecutor* executor,
                           aclrtStream stream) {
    if (!fn || !executor || (bytes && !data)) return -1;
    auto launch = reinterpret_cast<decltype(&aclnnMhcPost)>(fn);
    return launch(data, bytes, executor, stream);
}
