"""Load a torch .pt (zip) checkpoint into numpy without torch."""
import io, pickle, zipfile, collections
import numpy as np

_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64, "IntStorage": np.int32,
       "BoolStorage": np.bool_, "HalfStorage": np.float16, "ByteStorage": np.uint8, "BFloat16Storage": None}


class _StorageType:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    arr, = [storage]
    if len(size) == 0:
        return arr[offset].copy()
    itemstrides = tuple(s * arr.itemsize for s in stride)
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size), strides=itemstrides).copy()


def _rebuild_parameter(data, requires_grad, hooks, *a):
    return data


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
            return _rebuild_parameter
        if module == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module.startswith("torch") or module.startswith("numpy"):
            if module.startswith("numpy"):
                return super().find_class(module, name)
            if module == "torch" and name == "device":
                return lambda *a: str(a)
            if module == "torch" and name in ("float32", "float64", "int64"):
                return name
            return lambda *a, **k: ("<torch>", module, name, a)
        return super().find_class(module, name)

    def persistent_load(self, pid):
        typename, storage_type, key, location, numel = pid
        if isinstance(storage_type, _StorageType):
            dt = _DT[storage_type.name]
        else:  # torch>=2 untyped storage with dtype object
            dt = np.float32
        raw = self.zf.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(raw, dtype=dt)


def load(path):
    zf = zipfile.ZipFile(path)
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("/data.pkl")]
    return _Unpickler(io.BytesIO(zf.read(pkl)), zf, prefix).load()
