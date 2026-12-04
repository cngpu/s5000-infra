#include <Python.h>
#include <musa.h>
#include <musa_runtime_api.h>

#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void check(MUresult result, const char* operation) {
    if (result == MUSA_SUCCESS) return;
    const char* name = nullptr;
    muGetErrorName(result, &name);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name ? name : std::to_string(result)));
}

void runtime_check(musaError_t result, const char* operation) {
    if (result != musaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + musaGetErrorString(result));
    }
}

// Keep the primary context alive while operating on allocator addresses.
class DeviceContext {
public:
    explicit DeviceContext(int device) : device_(device) {
        runtime_check(musaGetDevice(&runtime_device_), "musaGetDevice");
        check(muCtxGetCurrent(&previous_), "muCtxGetCurrent");
        if (previous_ && runtime_device_ == device) {
            MUdevice current;
            check(muCtxGetDevice(&current), "muCtxGetDevice");
            if (current == device) return;
        }
        check(muDevicePrimaryCtxRetain(&retained_, device), "muDevicePrimaryCtxRetain");
        MUresult result = muCtxSetCurrent(retained_);
        if (result != MUSA_SUCCESS) {
            muDevicePrimaryCtxRelease(device);
            check(result, "muCtxSetCurrent");
        }
    }

    ~DeviceContext() {
        if (retained_) {
            muCtxSetCurrent(previous_);
            muDevicePrimaryCtxRelease(device_);
        }
    }

private:
    int device_;
    int runtime_device_;
    MUcontext previous_ = nullptr;
    MUcontext retained_ = nullptr;
};

struct Region {
    int device;
    size_t size;
    size_t aligned;
    unsigned long long owner;
    unsigned long long generation;
    MUmemGenericAllocationHandle allocation{};
    bool mapped = false;
    bool created = false;

    MUmemAllocationProp properties() const {
        MUmemAllocationProp prop{};
        prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        return prop;
    }

    bool supports(MUdevice_attribute attribute) const {
        int value = 0;
        return muDeviceGetAttribute(&value, attribute, device) == MUSA_SUCCESS && value == 1;
    }

    void release(MUdeviceptr ptr) {
        if (mapped) {
            check(muMemUnmap(ptr, aligned), "muMemUnmap");
            mapped = false;
        }
        if (created) {
            check(muMemRelease(allocation), "muMemRelease");
            created = false;
        }
    }

    void release_noexcept(MUdeviceptr ptr) noexcept {
        if (mapped && muMemUnmap(ptr, aligned) == MUSA_SUCCESS) mapped = false;
        if (!mapped && created && muMemRelease(allocation) == MUSA_SUCCESS) created = false;
    }

    MUmemAllocationProp create_properties() const {
        auto prop = properties();
        if (supports(MU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED)) {
            prop.requestedHandleTypes = MU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        }
        if (supports(MU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_MUSA_VMM_SUPPORTED)) {
            prop.allocFlags.gpuDirectRDMACapable = 1;
        }
        return prop;
    }

    void map(MUdeviceptr ptr) {
        if (mapped) return;
        if (!created) {
            auto prop = create_properties();
            MUresult result = muMemCreate(&allocation, aligned, &prop, 0);
            if ((prop.requestedHandleTypes || prop.allocFlags.gpuDirectRDMACapable) &&
                (result == MUSA_ERROR_NOT_PERMITTED || result == MUSA_ERROR_NOT_SUPPORTED ||
                 result == MUSA_ERROR_INVALID_VALUE)) {
                prop = properties();
                result = muMemCreate(&allocation, aligned, &prop, 0);
            }
            check(result, "muMemCreate");
            created = true;
        }
        try {
            check(muMemMap(ptr, aligned, 0, allocation, 0), "muMemMap");
            mapped = true;
            int devices;
            runtime_check(musaGetDeviceCount(&devices), "musaGetDeviceCount");
            std::vector<MUmemAccessDesc> access{
                {{MU_MEM_LOCATION_TYPE_DEVICE, device}, MU_MEM_ACCESS_FLAGS_PROT_READWRITE}
            };
            for (int peer = 0; peer < devices; ++peer) {
                int capable = 0;
                if (peer != device && musaDeviceCanAccessPeer(&capable, peer, device) == musaSuccess && capable) {
                    access.push_back({{MU_MEM_LOCATION_TYPE_DEVICE, peer}, MU_MEM_ACCESS_FLAGS_PROT_READWRITE});
                }
            }
            check(muMemSetAccess(ptr, aligned, access.data(), access.size()), "muMemSetAccess");
        } catch (...) {
            release_noexcept(ptr);
            throw;
        }
    }
};

std::mutex mutex;
std::unordered_map<MUdeviceptr, Region> regions;
unsigned long long next_generation = 1;
thread_local std::unordered_map<int, unsigned long long> owners;

MUdeviceptr allocate(size_t size, int device, unsigned long long pool) {
    if (!size) throw std::invalid_argument("VMM region size must be positive");
    DeviceContext guard(device);
    size_t granularity;
    Region region{device, size, 0, pool, 0};
    auto prop = region.create_properties();
    MUresult gran_result = muMemGetAllocationGranularity(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (gran_result != MUSA_SUCCESS) {
        prop = region.properties();
        check(muMemGetAllocationGranularity(&granularity, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM),
              "muMemGetAllocationGranularity");
    }
    if (size > std::numeric_limits<size_t>::max() - granularity) throw std::bad_alloc();
    region.aligned = (size + granularity - 1) / granularity * granularity;
    MUdeviceptr ptr;
    check(muMemAddressReserve(&ptr, region.aligned, 0, 0, 0), "muMemAddressReserve");
    try {
        region.map(ptr);
        std::lock_guard<std::mutex> lock(mutex);
        region.generation = next_generation++;
        regions.emplace(ptr, region);
    } catch (...) {
        region.release_noexcept(ptr);
        if (!region.mapped && !region.created) muMemAddressFree(ptr, region.aligned);
        throw;
    }
    return ptr;
}

Region& lookup(MUdeviceptr ptr, unsigned long long generation) {
    auto it = regions.find(ptr);
    if (it == regions.end() || (generation && it->second.generation != generation)) {
        throw std::runtime_error("MUSA VMM region was freed");
    }
    return it->second;
}

void destroy(MUdeviceptr ptr, Region& region) {
    region.release(ptr);
    check(muMemAddressFree(ptr, region.aligned), "muMemAddressFree");
    regions.erase(ptr);
}

PyObject* descriptor(MUdeviceptr ptr, const Region& region) {
    return Py_BuildValue("iKKKO", region.device, static_cast<unsigned long long>(region.size),
                         static_cast<unsigned long long>(ptr), region.generation,
                         region.mapped ? Py_True : Py_False);
}

template <PyObject* (*Function)(PyObject*, PyObject*)>
PyObject* translate(PyObject* self, PyObject* args) {
    try {
        return Function(self, args);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject* init_module(PyObject*, PyObject* args) {
    int device;
    unsigned long long next;
    if (!PyArg_ParseTuple(args, "iK", &device, &next)) return nullptr;
    const auto it = owners.find(device);
    const auto previous = it == owners.end() ? 0 : it->second;
    if (next) {
        owners[device] = next;
    } else {
        owners.erase(device);
    }
    return PyLong_FromUnsignedLongLong(previous);
}

PyObject* snapshot(PyObject*, PyObject* arg) {
    const auto pool = PyLong_AsUnsignedLongLong(arg);
    if (PyErr_Occurred()) return nullptr;
    std::vector<std::pair<MUdeviceptr, Region>> pool_regions;
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& entry : regions) {
            if (entry.second.owner == pool) pool_regions.emplace_back(entry);
        }
    }
    PyObject* entries = PyList_New(pool_regions.size());
    if (!entries) return nullptr;
    Py_ssize_t index = 0;
    for (const auto& [ptr, region] : pool_regions) {
        PyObject* entry = descriptor(ptr, region);
        if (!entry) {
            Py_DECREF(entries);
            return nullptr;
        }
        PyList_SET_ITEM(entries, index++, entry);
    }
    return entries;
}

PyObject* reserve(PyObject*, PyObject* args) {
    unsigned long long size;
    int device;
    if (!PyArg_ParseTuple(args, "Ki", &size, &device)) return nullptr;
    const MUdeviceptr ptr = allocate(size, device, 0);
    const Region region = [&] {
        std::lock_guard<std::mutex> lock(mutex);
        return lookup(ptr, 0);
    }();
    PyObject* entry = descriptor(ptr, region);
    if (!entry) {
        DeviceContext guard(device);
        std::lock_guard<std::mutex> lock(mutex);
        destroy(ptr, lookup(ptr, region.generation));
    }
    return entry;
}

enum class Action { Map, Unmap, Destroy };
template <Action action>
PyObject* update(PyObject*, PyObject* args) {
    unsigned long long address, generation;
    if (!PyArg_ParseTuple(args, "KK", &address, &generation)) return nullptr;
    const auto ptr = static_cast<MUdeviceptr>(address);
    std::lock_guard<std::mutex> lock(mutex);
    Region& region = lookup(ptr, generation);
    DeviceContext guard(region.device);
    if constexpr (action == Action::Map) region.map(ptr);
    if constexpr (action == Action::Unmap) region.release(ptr);
    if constexpr (action == Action::Destroy) destroy(ptr, region);
    Py_RETURN_NONE;
}

PyObject* copy_async(PyObject*, PyObject* args) {
    unsigned long long address, generation, host, stream;
    int to_device;
    if (!PyArg_ParseTuple(args, "KKKKp", &address, &generation, &host, &stream, &to_device)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex);
    Region& region = lookup(address, generation);
    if (!region.mapped) throw std::runtime_error("MUSA VMM region is asleep");
    DeviceContext guard(region.device);
    auto* gpu = reinterpret_cast<void*>(address);
    auto* cpu = reinterpret_cast<void*>(host);
    runtime_check(musaMemcpyAsync(to_device ? gpu : cpu, to_device ? cpu : gpu, region.size,
                                  to_device ? musaMemcpyHostToDevice : musaMemcpyDeviceToHost,
                                  reinterpret_cast<musaStream_t>(stream)),
                  "musaMemcpyAsync");
    Py_RETURN_NONE;
}

PyObject* zero_async(PyObject*, PyObject* args) {
    unsigned long long address, generation, stream;
    if (!PyArg_ParseTuple(args, "KKK", &address, &generation, &stream)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex);
    Region& region = lookup(address, generation);
    if (!region.mapped) throw std::runtime_error("MUSA VMM region is asleep");
    DeviceContext guard(region.device);
    runtime_check(musaMemsetAsync(reinterpret_cast<void*>(address), 0, region.size,
                                  reinterpret_cast<musaStream_t>(stream)),
                  "musaMemsetAsync");
    Py_RETURN_NONE;
}

PyObject* synchronize_active_devices(PyObject*, PyObject*) {
    int devices = 0;
    runtime_check(musaGetDeviceCount(&devices), "musaGetDeviceCount");
    for (int dev = 0; dev < devices; ++dev) {
        unsigned int flags = 0;
        int active = 0;
        if (muDevicePrimaryCtxGetState(dev, &flags, &active) == MUSA_SUCCESS && active) {
            DeviceContext guard(dev);
            runtime_check(musaDeviceSynchronize(), "musaDeviceSynchronize");
        }
    }
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"init_module", translate<init_module>, METH_VARARGS, nullptr},
    {"snapshot", translate<snapshot>, METH_O, nullptr},
    {"reserve", translate<reserve>, METH_VARARGS, nullptr},
    {"python_create_and_map", translate<update<Action::Map>>, METH_VARARGS, nullptr},
    {"python_unmap_and_release", translate<update<Action::Unmap>>, METH_VARARGS, nullptr},
    {"destroy", translate<update<Action::Destroy>>, METH_VARARGS, nullptr},
    {"copy_async", translate<copy_async>, METH_VARARGS, nullptr},
    {"zero_async", translate<zero_async>, METH_VARARGS, nullptr},
    {"synchronize_active_devices", translate<synchronize_active_devices>, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "musa_cumem_allocator", nullptr, -1, methods};
}  // namespace

extern "C" void* my_malloc(size_t size, int device, musaStream_t) {
    try {
        const auto owner = owners.find(device);
        if (owner == owners.end()) throw std::runtime_error("VMM allocation outside its tagged pool");
        return reinterpret_cast<void*>(allocate(size, device, owner->second));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "MUSA VMM allocation failed: %s\n", error.what());
        return nullptr;
    }
}

extern "C" void my_free(void* address, size_t, int device, musaStream_t) {
    if (!address) return;
    try {
        DeviceContext guard(device);
        const auto ptr = reinterpret_cast<MUdeviceptr>(address);
        bool mapped;
        {
            std::lock_guard<std::mutex> lock(mutex);
            mapped = lookup(ptr, 0).mapped;
        }
        if (mapped) runtime_check(musaDeviceSynchronize(), "musaDeviceSynchronize");
        std::lock_guard<std::mutex> lock(mutex);
        destroy(ptr, lookup(ptr, 0));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "MUSA VMM free failed: %s\n", error.what());
    }
}

PyMODINIT_FUNC PyInit_musa_cumem_allocator() {
    return PyModule_Create(&module);
}
