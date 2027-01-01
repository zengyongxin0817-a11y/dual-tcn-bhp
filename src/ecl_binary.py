"""Read big endian Eclipse/OPM Fortran-record arrays for static grid checks."""

from pathlib import Path
import re
import struct
import numpy as np

WIDTH = {"INTE": 4, "REAL": 4, "DOUB": 8, "LOGI": 4, "CHAR": 8, "MESS": 0}
DTYPE = {"INTE": ">i4", "REAL": ">f4", "DOUB": ">f8", "LOGI": ">i4"}


def record(f):
    head = f.read(4)
    if not head:
        return None
    n = struct.unpack(">i", head)[0]
    assert n >= 0 and n < 2**28, n
    b = f.read(n)
    assert len(b) == n and f.read(4) == head, f.tell()
    return b


def arrays(path):
    with Path(path).open("rb") as f:
        while (header := record(f)) is not None:
            assert len(header) == 16, (path, f.tell(), len(header))
            name, count, typ = struct.unpack(">8si4s", header)
            name, typ = name.decode("ascii").strip(), typ.decode("ascii")
            if count < 0 or typ == "X231":
                raise ValueError(f"Unsupported 64-bit Eclipse record {name} {typ}")
            width = int(typ[1:]) if re.fullmatch("C[0-9]{3}", typ) else WIDTH[typ]
            n = count * width
            chunks = bytearray()
            while len(chunks) < n:
                part = record(f)
                assert part is not None and len(part) % width == 0, (name, f.tell())
                chunks.extend(part)
            assert len(chunks) == n, (name, count)
            if typ in DTYPE:
                a = np.frombuffer(chunks, dtype=DTYPE[typ]).astype(
                    np.dtype(DTYPE[typ]).newbyteorder("=")
                )
            elif width:
                a = np.char.strip(np.frombuffer(chunks, dtype=f"S{width}").astype(str))
            else:
                a = np.empty(0)
            yield name, a
