"""Arrays of an uncompressed .npz as memory maps, so that a slice reads only its own bytes. Ours (AI-written, for Nicholas Hernandez)."""

import struct
import zipfile

import numpy as np


class Stored:
    def __init__(s, path):
        s.path = path
        with zipfile.ZipFile(path) as z:
            s.at = {i.filename[:-4]: (i.header_offset, i.compress_type) for i in z.infolist()}
        s.files = list(s.at)

    def __getitem__(s, name):
        at, kind = s.at[name]
        if kind:
            return np.load(s.path)[name]
        with open(s.path, 'rb') as f:
            f.seek(at + 26)
            a, b = struct.unpack('<HH', f.read(4))
            f.seek(at + 30 + a + b)
            v = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = read(f)
            if not shape or 0 in shape or dtype.hasobject:
                return np.load(s.path)[name]
            return np.memmap(s.path, dtype, 'r', f.tell(), shape, 'F' if fortran else 'C')
