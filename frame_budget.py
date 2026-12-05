"""A coarse local training-cache recommendation, not a reservation of system RAM."""
import ctypes
import sys

MIB = 1024 ** 2


def cache_mib(total, available):
    if total <= 0 or not 0 <= available <= total:
        return 192
    # Never target more than 1/32 of physical RAM or 1/8 of presently available
    # RAM. Discrete tiers avoid reacting to every small change in free memory.
    allowance = min(total // 32, available // 8) // MIB
    return next((m for m in (768, 384, 192, 96, 48) if m <= allowance), 0)


def training_cache_mib():
    if sys.platform != 'win32':
        return 192  # unknown host/container limit: preserve the original budget

    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
            (key, ctypes.c_uint64) for key in ('total', 'available', 'page_total', 'page_avail',
                                             'virtual_total', 'virtual_avail', 'extended')
        ]

    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 192
    return cache_mib(status.total, status.available)
