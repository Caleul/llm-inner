"""Read-only system Metal resource accounting for reference-side measurements."""
import ctypes
import platform


def allocated_bytes():
    if platform.system()!='Darwin':raise RuntimeError('Metal accounting requires macOS')
    metal=ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal')
    objc=ctypes.CDLL('/usr/lib/libobjc.A.dylib')
    metal.MTLCreateSystemDefaultDevice.restype=ctypes.c_void_p
    objc.sel_registerName.argtypes=[ctypes.c_char_p];objc.sel_registerName.restype=ctypes.c_void_p
    address=ctypes.cast(objc.objc_msgSend,ctypes.c_void_p).value
    send_size=ctypes.CFUNCTYPE(ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p)(address)
    send_void=ctypes.CFUNCTYPE(None,ctypes.c_void_p,ctypes.c_void_p)(address)
    device=metal.MTLCreateSystemDefaultDevice()
    if not device:raise RuntimeError('Metal device unavailable')
    try:return int(send_size(device,objc.sel_registerName(b'currentAllocatedSize')))
    finally:send_void(device,objc.sel_registerName(b'release'))
