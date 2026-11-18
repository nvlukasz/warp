#include <dlfcn.h>
#include <cstring>

#include <cuda.h>
#include <cudaTypedefs.h>

#include "Neon/Neon.h"
#include "Neon/core/core.h"
#include "Neon/py/CudaDriver.h"
#include "Neon/py/macros.h"
#include "Neon/set/container/ContainerAPI.h"
#include "Neon/set/container/Loader.h"
#include <limits>

namespace Neon::py {
namespace {
struct RestoreCudaContext
{
    CUcontext previous = nullptr;
    RestoreCudaContext() { cuCtxGetCurrent(&previous); }
    ~RestoreCudaContext() { cuCtxSetCurrent(previous); }
};
}  // namespace

CudaDriver::CudaDriver(Neon::Backend* bk_prt)
{
    Neon::init();
    this->backend = *bk_prt;
    cu_devices = backend.newDataSet<CUdevice>();
    cu_contexts = backend.newDataSet<CUcontext>();

    auto     dev_list = backend.devSet();
    CUresult res = cuInit(0);
    check_cuda_res(res, "cuInit");

    int const ndevs = backend.getDeviceCount();
    auto      devSet = backend.devSet();
#pragma omp parallel for num_threads(ndevs)
    for (int setIdx = 0; setIdx < ndevs; setIdx++) {
        Neon::sys::DeviceID devId = devSet.devId(setIdx);
        int                 cuda_dev_idx = devId.idx();
        CUresult res = cuDeviceGet(&cu_devices[setIdx], cuda_dev_idx);
        check_cuda_res(res, std::string("cuDeviceGet (dev ") + std::to_string(cuda_dev_idx) + std::string(")"));

        res = cuDevicePrimaryCtxRetain(&cu_contexts[setIdx], cu_devices[setIdx]);
        check_cuda_res(res, "cuDevicePrimaryCtxRetain");
    }

    // kernelSet = bk.newDataSet<void*>([](Neon::SetIdx const&, void*& ptr) {
    //     ptr = nullptr;
    // });
}

CudaDriver::~CudaDriver()
{
    // Destruction can follow asynchronous scheduling; keep executable storage
    // alive until every launch in its owning context has completed.
    CUcontext previous = nullptr;
    cuCtxGetCurrent(&previous);
    for (int device = 0; device < backend.getDeviceCount(); ++device) {
        cuCtxSetCurrent(cu_contexts[device]);
        cuCtxSynchronize();
        for (const auto& entry : modules) {
            if (entry.first == device) {
                cuModuleUnload(entry.second);
            }
        }
        cuDevicePrimaryCtxRelease(cu_devices[device]);
    }
    cuCtxSetCurrent(previous);
}

auto CudaDriver::load_kernel(int device_index, const char* path, const char* symbol) -> kernel
{
    if (device_index < 0 || device_index >= backend.getDeviceCount()) {
        throw std::out_of_range("Neon CUDA device index is out of range");
    }
    CUcontext previous = nullptr;
    check_cuda_res(cuCtxGetCurrent(&previous), "cuCtxGetCurrent");
    check_cuda_res(cuCtxSetCurrent(cu_contexts[device_index]), "cuCtxSetCurrent");
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    CUresult status = cuModuleLoad(&module, path);
    if (status == CUDA_SUCCESS) {
        status = cuModuleGetFunction(&function, module, symbol);
    }
    if (status == CUDA_SUCCESS) {
        modules.emplace_back(device_index, module);
    } else if (module) {
        cuModuleUnload(module);
    }
    cuCtxSetCurrent(previous);
    check_cuda_res(status, "load external Warp kernel");
    return reinterpret_cast<kernel>(function);
}


auto CudaDriver::run_kernel(
    Neon::set::DataSet<kernel> const&  kernelSet,
    Neon::set::LaunchParameters const& launch_params,
    Neon::StreamIdx                    streamIdx) -> void
{
    [[maybe_unused]] auto& streamSet = backend.streamSet(streamIdx);
    int const              ndevs = backend.getDeviceCount();
    #pragma omp parallel for num_threads(ndevs)
    for (int setIdx = 0; setIdx < ndevs; setIdx++) {
        RestoreCudaContext restore_context;
        backend.devSet().setActiveDevContext(setIdx);

        cudaStream_t const& cuda_stream = streamSet.cudaStream(setIdx);
        CUstream            driverStream = (CUstream)cuda_stream;
        CUfunction          function = static_cast<CUfunction>(kernelSet[setIdx]);
        auto&               launch_info = launch_params[setIdx];
        //std::cout << "setIdx " << setIdx << " function " << function << std::endl;
        // auto const cudaGrid = launch_info.cudaGrid();
        // auto const cudaBlock = launch_info.cudaBlock();

        // Set the created context as the current context
        CUresult res = cuCtxSetCurrent(cu_contexts[setIdx]);
        check_cuda_res(res, "cuCtxSetCurrent");
        // The public external entry point has no hidden Warp launch arguments.
        // Native Neon span operations consume CUDA's physical grid/block IDs.
        res = cuLaunchKernel(
            function,
            launch_info.cudaGrid().x,
            launch_info.cudaGrid().y,
            launch_info.cudaGrid().z,
            launch_info.cudaBlock().x,
            launch_info.cudaBlock().y,
            launch_info.cudaBlock().z,
            0,
            driverStream,
            nullptr,
            0);

        check_cuda_res(res, "cuLaunchKernel");
        //cuCtxSynchronize();

    }
}

auto CudaDriver::get_bk_prt() -> Neon::Backend*
{
    return &backend;
}

}  // namespace Neon::py

extern "C" int cuda_driver_new(void** handle, void* bk_handle)
{
    NEON_PY_PRINT_BEGIN((*handle));
    auto* backendPtr = reinterpret_cast<Neon::Backend*>(bk_handle);
    auto  cuda_driver = new (std::nothrow) Neon::py::CudaDriver(backendPtr);
    (*handle) = reinterpret_cast<void*>(cuda_driver);
    NEON_PY_PRINT_END((*handle));

    return 0;
}

extern "C" int cuda_driver_delete(void** handle)
{
    NEON_PY_PRINT_BEGIN((*handle));
    ;
    auto* cuda_driver_ptr = reinterpret_cast<Neon::py::CudaDriver*>(*handle);

    if (cuda_driver_ptr != nullptr) {
        delete cuda_driver_ptr;
    }
    *handle = nullptr;
    NEON_PY_PRINT_END((*handle));
    return 0;
}
extern "C" int cuda_driver_load_kernel(void* handle, int device_index, const char* path,
                                       const char* symbol, void** result)
{
    try {
        *result = reinterpret_cast<Neon::py::CudaDriver*>(handle)->load_kernel(device_index, path, symbol);
        return 0;
    } catch (const std::exception& error) {
        fprintf(stderr, "Neon external kernel load failed: %s\n", error.what());
        *result = nullptr;
        return -1;
    }
}
