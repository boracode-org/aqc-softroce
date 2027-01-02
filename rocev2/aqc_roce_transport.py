"""Python ctypes bindings for Zeus AQC113 Ring-1 SoftRoCE (libaqc_roce.dylib, ABI v2)
and Linux ibverbs peer (libibv_roce_peer.so, ABI v2)."""
from __future__ import annotations

import ctypes
from pathlib import Path

AQC_ROCE_ABI_VERSION = 2
AQC_ERR_IO = -5
AQC_ERR_AGAIN = -11
AQC_ERR_PARAM = -22
AQC_ERR_PROTO = -71
AQC_ERR_OVERFLOW = -75
AQC_ERR_TIMEOUT = -110


class AqcRoceClient:
    """Zero-syscall poll-mode RoCEv2 RC transport on Apple Silicon AQC113 (en0 stays 100% live)."""

    def __init__(
        self,
        lib_path: str | Path,
        *,
        sidecar_q: int = 1,
        src_mac: str,
        dst_mac: str,
        local_ip6: str,
        peer_ip6: str,
        local_qpn: int,
        local_psn: int,
        remote_qpn: int,
        remote_psn: int,
        remote_rkey: int,
        remote_vaddr: int,
        keep_l0_ns: int = 9000,
        mtu: int = 1024,
    ) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.aqc_roce_abi_version.argtypes = []
        self._lib.aqc_roce_abi_version.restype = ctypes.c_uint32
        self._lib.aqc_roce_emergency_close_all.argtypes = []
        self._lib.aqc_roce_emergency_close_all.restype = None

        self._lib.aqc_roce_open.argtypes = [
            ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        self._lib.aqc_roce_open.restype = ctypes.c_void_p

        self._lib.aqc_roce_set_mtu.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._lib.aqc_roce_set_mtu.restype = ctypes.c_int

        self._lib.aqc_roce_write.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32]
        self._lib.aqc_roce_write.restype = ctypes.c_int

        self._lib.aqc_roce_read.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32]
        self._lib.aqc_roce_read.restype = ctypes.c_int

        self._lib.aqc_roce_send_msg.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        self._lib.aqc_roce_send_msg.restype = ctypes.c_int

        self._lib.aqc_roce_recv_msg.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ]
        self._lib.aqc_roce_recv_msg.restype = ctypes.c_int

        self._lib.aqc_roce_recv_stream.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
        ]
        self._lib.aqc_roce_recv_stream.restype = ctypes.c_int64

        self._lib.aqc_roce_close.argtypes = [ctypes.c_void_p]
        self._lib.aqc_roce_close.restype = None

        self.abi_version = int(self._lib.aqc_roce_abi_version())
        self._ctx = self._lib.aqc_roce_open(
            sidecar_q,
            src_mac.encode(), dst_mac.encode(),
            local_ip6.encode(), peer_ip6.encode(),
            local_qpn, local_psn,
            remote_qpn, remote_psn,
            remote_rkey, remote_vaddr,
            keep_l0_ns,
        )
        if not self._ctx:
            raise RuntimeError("aqc_roce_open failed (check root privileges and AqcDirectRing.kext)")
        if mtu != 1024:
            rc = self._lib.aqc_roce_set_mtu(self._ctx, mtu)
            if rc != 0:
                self.close()
                raise RuntimeError(f"aqc_roce_set_mtu({mtu}) failed rc={rc}")
        self._rx_max = 8 * 1024 * 1024
        self._rx_buf = ctypes.create_string_buffer(self._rx_max)
        self._rx_tag = ctypes.c_uint32(0)

    def send_msg(self, seq: int, tag: int, data: bytes | bytearray | memoryview) -> None:
        n = len(data)
        buf = ctypes.c_char_p(data) if isinstance(data, bytes) else (
            (ctypes.c_char * n).from_buffer(data) if n else None
        )
        rc = self._lib.aqc_roce_send_msg(self._ctx, seq, tag, buf, n)
        if rc != 0:
            raise RuntimeError(f"aqc_roce_send_msg(seq={seq}, len={n}) failed rc={rc}")

    def recv_msg(self, expected_seq: int, max_len: int = 1048576, timeout_ms: int = 15000) -> tuple[int, bytes]:
        cap = min(max_len, self._rx_max)
        n = self._lib.aqc_roce_recv_msg(
            self._ctx, expected_seq, ctypes.byref(self._rx_tag), self._rx_buf, cap, timeout_ms
        )
        if n < 0:
            raise RuntimeError(f"aqc_roce_recv_msg(seq={expected_seq}) failed rc={n}")
        return int(self._rx_tag.value), ctypes.string_at(self._rx_buf, n)

    def poll_recv_stream_into(
        self,
        expected_seq: int,
        dst_buf: ctypes.Array[ctypes.c_char] | bytearray,
        max_len: int,
        timeout_ms: int = 15000,
    ) -> tuple[int, int]:
        """Receive bulk stream directly into caller-owned buffer (zero intermediate copy).
        Returns (rc_or_nbytes, tag). When timeout_ms == 0 and empty, returns (AQC_ERR_AGAIN, 0)."""
        ptr = dst_buf if isinstance(dst_buf, ctypes.Array) else (ctypes.c_char * max_len).from_buffer(dst_buf)
        n = int(self._lib.aqc_roce_recv_stream(
            self._ctx, expected_seq, ctypes.byref(self._rx_tag), ptr, max_len, timeout_ms
        ))
        return n, int(self._rx_tag.value) if n >= 0 else 0

    def emergency_close_all(self) -> None:
        self._lib.aqc_roce_emergency_close_all()

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.aqc_roce_close(self._ctx)
            self._ctx = None

    def __enter__(self) -> AqcRoceClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class IbvRocePeer:
    """Linux libibverbs RoCEv2 RC peer with zero-syscall DRAM-poll RX and pipelined IBV_WR_SEND TX."""

    def __init__(self, lib_path: str | Path, dev_name: str, gid_idx: int = -1, mtu: int = 1024) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.ibv_peer_abi_version.argtypes = []
        self._lib.ibv_peer_abi_version.restype = ctypes.c_uint32
        self._lib.ibv_peer_find_rocev2_ll_gid.argtypes = [ctypes.c_char_p]
        self._lib.ibv_peer_find_rocev2_ll_gid.restype = ctypes.c_int

        self._lib.ibv_peer_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        self._lib.ibv_peer_open.restype = ctypes.c_void_p
        self._lib.ibv_peer_qpn.argtypes = [ctypes.c_void_p]
        self._lib.ibv_peer_qpn.restype = ctypes.c_uint32
        self._lib.ibv_peer_psn.argtypes = [ctypes.c_void_p]
        self._lib.ibv_peer_psn.restype = ctypes.c_uint32
        self._lib.ibv_peer_rkey.argtypes = [ctypes.c_void_p]
        self._lib.ibv_peer_rkey.restype = ctypes.c_uint32
        self._lib.ibv_peer_vaddr.argtypes = [ctypes.c_void_p]
        self._lib.ibv_peer_vaddr.restype = ctypes.c_uint64
        self._lib.ibv_peer_gid.argtypes = [ctypes.c_void_p]
        self._lib.ibv_peer_gid.restype = ctypes.c_char_p
        self._lib.ibv_peer_gid_index.argtypes = [ctypes.c_void_p]
        self._lib.ibv_peer_gid_index.restype = ctypes.c_int
        self._lib.ibv_peer_connect.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p]
        self._lib.ibv_peer_connect.restype = ctypes.c_int
        self._lib.ibv_peer_recv_msg.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ]
        self._lib.ibv_peer_recv_msg.restype = ctypes.c_int
        self._lib.ibv_peer_send_msg.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        self._lib.ibv_peer_send_msg.restype = ctypes.c_int
        self._lib.ibv_peer_send_stream.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64]
        self._lib.ibv_peer_send_stream.restype = ctypes.c_int
        self._lib.ibv_peer_close.argtypes = [ctypes.c_void_p]
        self._lib.ibv_peer_close.restype = None

        self.abi_version = int(self._lib.ibv_peer_abi_version())
        self._p = self._lib.ibv_peer_open(dev_name.encode(), gid_idx, mtu)
        if not self._p:
            raise RuntimeError(f"ibv_peer_open({dev_name}, gid={gid_idx}) failed")
        self._rx_max = 7 * 1024 * 1024
        self._rx_buf = ctypes.create_string_buffer(self._rx_max)
        self._rx_tag = ctypes.c_uint32(0)

    @property
    def info(self) -> dict[str, int | str]:
        return {
            "qpn": int(self._lib.ibv_peer_qpn(self._p)),
            "psn": int(self._lib.ibv_peer_psn(self._p)),
            "rkey": int(self._lib.ibv_peer_rkey(self._p)),
            "vaddr": int(self._lib.ibv_peer_vaddr(self._p)),
            "gid": self._lib.ibv_peer_gid(self._p).decode(),
            "gid_idx": int(self._lib.ibv_peer_gid_index(self._p)),
            "abi_version": self.abi_version,
        }

    def connect(self, rem_qpn: int, rem_psn: int, rem_gid_hex: str) -> None:
        rc = self._lib.ibv_peer_connect(self._p, rem_qpn, rem_psn, rem_gid_hex.encode())
        if rc != 0:
            raise RuntimeError(f"ibv_peer_connect failed rc={rc}")

    def recv_msg(self, expected_seq: int, max_len: int = 7 * 1024 * 1024, timeout_ms: int = 30000) -> tuple[int, bytes]:
        cap = min(max_len, self._rx_max)
        n = self._lib.ibv_peer_recv_msg(
            self._p, expected_seq, ctypes.byref(self._rx_tag), self._rx_buf, cap, timeout_ms
        )
        if n < 0:
            raise RuntimeError(f"ibv_peer_recv_msg(seq={expected_seq}) failed rc={n}")
        return int(self._rx_tag.value), ctypes.string_at(self._rx_buf, n)

    def send_msg(self, seq: int, tag: int, data: bytes | bytearray | memoryview) -> None:
        n = len(data)
        buf = ctypes.c_char_p(data) if isinstance(data, bytes) else (
            (ctypes.c_char * n).from_buffer(data) if n else None
        )
        rc = self._lib.ibv_peer_send_msg(self._p, seq, tag, buf, n)
        if rc != 0:
            raise RuntimeError(f"ibv_peer_send_msg(seq={seq}, len={n}) failed rc={rc}")

    def send_stream(self, seq: int, tag: int, data: ctypes.Array[ctypes.c_char] | bytearray | bytes, total_len: int | None = None) -> None:
        n = len(data) if total_len is None else total_len
        if isinstance(data, ctypes.Array):
            ptr = data
        elif isinstance(data, bytes):
            ptr = ctypes.c_char_p(data)
        else:
            ptr = (ctypes.c_char * n).from_buffer(data) if n else None
        rc = self._lib.ibv_peer_send_stream(self._p, seq, tag, ptr, n)
        if rc != 0:
            raise RuntimeError(f"ibv_peer_send_stream(seq={seq}, len={n}) failed rc={rc}")

    def close(self) -> None:
        if getattr(self, "_p", None):
            self._lib.ibv_peer_close(self._p)
            self._p = None

    def __enter__(self) -> IbvRocePeer:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
