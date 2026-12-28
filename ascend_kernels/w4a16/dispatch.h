#pragma once
#include "kernel_operator.h"

// Metadata for the two entry points in one loadable mixed AI Core image.
// Both records declare one Cube and two vector subblocks per logical block.
#define OP_META_IMPL(x) #x
#define OP_META(x) OP_META_IMPL(x)
#define OP_JOIN_IMPL(x, y) x##y
#define OP_JOIN(x, y) OP_JOIN_IMPL(x, y)
#if defined(__DAV_C220_CUBE__)
#define OP_NAME(fn) OP_JOIN(fn, _mix_aic)
#elif defined(__DAV_C220_VEC__)
#define OP_NAME(fn) OP_JOIN(fn, _mix_aiv)
#else
#error "Compile the two 910B engines independently"
#endif
#define OP_MIX(fn)                                                                                       \
    static const FunLevelMixCoreType OP_JOIN(desc_, fn)                                                  \
        __attribute__((used, section(".ascend.meta." OP_META(OP_NAME(fn))))) = {                         \
            {{F_TYPE_KTYPE, 4}, K_TYPE_MIX_AIC_MAIN}, {{F_TYPE_MIX_TASK_RATION, 4}, 1, 2}};              \
    extern "C" __global__ __aicore__ void OP_NAME(fn)
