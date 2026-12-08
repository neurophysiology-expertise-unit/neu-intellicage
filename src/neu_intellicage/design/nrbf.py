"""Minimal MS-NRBF (.NET BinaryFormatter) reader that keeps byte offsets.

IntelliCage Designer saves .experiment files with BinaryFormatter. This reader turns one into
a tree of plain Python objects and records, for every primitive and string value, where its
bytes sit in the file. Editing a value is then a byte splice, so an unedited file round-trips
exactly. Spec: [MS-NRBF] sections 2.1-2.7.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

PRIM = {1: ("?", 1), 2: ("B", 1), 6: ("d", 8), 7: ("h", 2), 8: ("i", 4), 9: ("q", 8),
        10: ("b", 1), 11: ("f", 4), 12: ("q", 8), 13: ("q", 8), 14: ("H", 2), 15: ("I", 4),
        16: ("Q", 8)}
PRIM_NAME = {1: "bool", 2: "byte", 3: "char", 5: "decimal", 6: "double", 7: "int16", 8: "int32",
             9: "int64", 10: "sbyte", 11: "single", 12: "timespan", 13: "datetime", 14: "uint16",
             15: "uint32", 16: "uint64", 18: "string"}


@dataclass
class Slot:
    """Where one editable value lives: [start, end) in the file, and how it is encoded."""
    start: int
    end: int
    kind: str          # a PRIM_NAME, or "string"
    value: object


@dataclass
class Obj:
    id: int
    cls: str
    library: str
    members: dict = field(default_factory=dict)   # name -> value | Ref | Obj | list
    spans: dict = field(default_factory=dict)     # name -> (start, end) of the bytes encoding it


@dataclass
class Ref:
    id: int


class Null:
    def __repr__(self):
        return "null"


NULL = Null()


class Reader:
    def __init__(self, data: bytes):
        self.b = data
        self.p = 0
        self.objects: dict[int, object] = {}
        self.classes: dict[int, tuple] = {}       # object id -> (name, members, types, extra, lib)
        self.libraries: dict[int, str] = {}
        self.slots: list[Slot] = []
        self.root_id = None
        self.elem_spans: dict[int, list] = {}    # array object id -> [(start, end)] per element record

    # ---- primitives -------------------------------------------------------
    def u8(self):
        v = self.b[self.p]; self.p += 1; return v

    def i32(self):
        v = struct.unpack_from("<i", self.b, self.p)[0]; self.p += 4; return v

    def lps(self, slot=False):
        start = self.p
        n, shift = 0, 0
        while True:
            c = self.u8(); n |= (c & 0x7F) << shift; shift += 7
            if not c & 0x80:
                break
        s = self.b[self.p:self.p + n].decode("utf-8"); self.p += n
        if slot:
            self.slots.append(Slot(start, self.p, "string", s))
        return s

    def prim(self, t):
        start = self.p
        if t == 18:
            return self.lps(slot=True)
        if t == 5:                                   # decimal as string
            v = self.lps(); self.slots.append(Slot(start, self.p, "decimal", v)); return v
        if t == 3:                                   # char: one UTF-8 code point
            first = self.b[self.p]
            n = 1 if first < 0x80 else 2 if first < 0xE0 else 3 if first < 0xF0 else 4
            v = self.b[self.p:self.p + n].decode("utf-8"); self.p += n
        else:
            fmt, n = PRIM[t]
            v = struct.unpack_from("<" + fmt, self.b, self.p)[0]; self.p += n
        self.slots.append(Slot(start, self.p, PRIM_NAME[t], v))
        return v

    # ---- records ----------------------------------------------------------
    def class_info(self):
        oid = self.i32(); name = self.lps(); n = self.i32()
        return oid, name, [self.lps() for _ in range(n)]

    def member_types(self, n):
        types = [self.u8() for _ in range(n)]
        extra = []
        for t in types:
            if t in (0, 7):
                extra.append(self.u8())
            elif t == 3:
                extra.append(self.lps())
            elif t == 4:
                extra.append((self.lps(), self.i32()))
            else:
                extra.append(None)
        return types, extra

    def values(self, oid, name, members, types, extra, lib):
        o = Obj(oid, name, lib)
        self.objects[oid] = o
        for m, t, x in zip(members, types, extra):
            start = self.p
            o.members[m] = self.prim(x) if t == 0 else self.record()
            o.spans[m] = (start, self.p)
        return o

    def record(self):
        rt = self.u8()
        if rt == 0:
            self.root_id = self.i32(); self.i32(); self.i32(); self.i32(); return None
        if rt == 12:
            lid = self.i32(); self.libraries[lid] = self.lps(); return self.record()
        if rt in (4, 5):
            oid, name, members = self.class_info()
            types, extra = self.member_types(len(members))
            lib = self.libraries.get(self.i32(), "") if rt == 5 else "mscorlib"
            self.classes[oid] = (name, members, types, extra, lib)
            return self.values(oid, name, members, types, extra, lib)
        if rt == 1:
            oid = self.i32(); meta = self.i32()
            name, members, types, extra, lib = self.classes[meta]
            self.classes[oid] = self.classes[meta]
            return self.values(oid, name, members, types, extra, lib)
        if rt in (2, 3):
            raise NotImplementedError(f"record type {rt} (members without types) at {self.p - 1}")
        if rt == 6:
            oid = self.i32(); s = self.lps(slot=True); self.objects[oid] = s; return s
        if rt == 8:
            return self.prim(self.u8())
        if rt == 9:
            return Ref(self.i32())
        if rt == 10:
            return NULL
        if rt == 13:
            return ("nulls", self.u8())
        if rt == 14:
            return ("nulls", self.i32())
        if rt == 15:
            oid = self.i32(); n = self.i32(); t = self.u8()
            arr = [self.prim(t) for _ in range(n)]; self.objects[oid] = arr; return arr
        if rt in (16, 17):
            oid = self.i32(); n = self.i32()
            arr = self.elements(n, oid); self.objects[oid] = arr; return arr
        if rt == 7:
            oid = self.i32(); kind = self.u8(); rank = self.i32()
            lengths = [self.i32() for _ in range(rank)]
            if kind in (3, 4, 5):
                [self.i32() for _ in range(rank)]
            t = self.u8()
            x = self.member_types_one(t)
            total = 1
            for n in lengths:
                total *= n
            arr = [self.prim(x) for _ in range(total)] if t == 0 else self.elements(total, oid)
            self.objects[oid] = arr
            return arr
        raise ValueError(f"unknown record type {rt} at {self.p - 1}")

    def member_types_one(self, t):
        if t in (0, 7):
            return self.u8()
        if t == 3:
            return self.lps()
        if t == 4:
            return (self.lps(), self.i32())
        return None

    def elements(self, n, oid=None):
        out = []
        spans = self.elem_spans.setdefault(oid, []) if oid is not None else []
        while len(out) < n:
            start = self.p
            r = self.record()
            spans.append((start, self.p, len(out)))
            if isinstance(r, tuple) and r and r[0] == "nulls":
                out.extend([NULL] * r[1])
            else:
                out.append(r)
        return out

    def read(self):
        while self.p < len(self.b):
            if self.b[self.p] == 11:
                self.p += 1
                break
            self.record()
        return self


def load(path):
    data = open(path, "rb").read()
    return Reader(data).read(), data


def resolve(r: Reader, v, seen=None, depth=0, maxdepth=40):
    """Plain nested dict/list view of the object graph (references followed once)."""
    seen = set() if seen is None else seen
    if isinstance(v, Ref):
        if v.id in seen:
            return {"$ref": v.id}
        v = r.objects.get(v.id, {"$missing": v.id})
    if isinstance(v, Obj):
        if v.id in seen or depth > maxdepth:
            return {"$ref": v.id, "$cls": v.cls}
        seen.add(v.id)
        return {"$cls": v.cls, "$id": v.id,
                **{k: resolve(r, x, seen, depth + 1) for k, x in v.members.items()}}
    if isinstance(v, list):
        return [resolve(r, x, seen, depth + 1) for x in v]
    if isinstance(v, Null):
        return None
    return v


if __name__ == "__main__":
    import sys
    rd, data = load(sys.argv[1])
    print(f"parsed {rd.p}/{len(data)} bytes, {len(rd.objects)} objects, {len(rd.slots)} slots, root {rd.root_id}")
