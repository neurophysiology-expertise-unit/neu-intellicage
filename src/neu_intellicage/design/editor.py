"""Edit an IntelliCage .experiment by splicing bytes into a template design.

Every edit replaces the exact bytes that encode one member, so everything not edited (the
editor's drawing state, GUIDs, unknown fields) is carried over unchanged, and a design saved
with no edits is byte-identical to its template. New structure (an extra unit, connection or
cluster) is out of scope: start from a template that already has it.
"""
from __future__ import annotations

import struct

from . import nrbf
from . import semantic as S

ENUM_SIZE = {"int32": "<i", "int16": "<h", "byte": "<B", "int64": "<q"}


def lps(s: str) -> bytes:
    b = s.encode("utf-8"); n = len(b); out = bytearray()
    while True:
        c = n & 0x7F; n >>= 7
        out.append(c | (0x80 if n else 0))
        if not n:
            return bytes(out) + b


class Design:
    def __init__(self, path):
        self.path = path
        self.r, self.data = nrbf.load(path)
        self.edits: list[tuple[int, int, bytes]] = []
        self.next_id = max(i for i in self.r.objects if isinstance(i, int)) + 1

    # ---- low level --------------------------------------------------------
    def d(self, x):
        return S.deref(self.r, x)

    def objects(self, short):
        return [o for o in self.r.objects.values() if isinstance(o, nrbf.Obj) and S.short(o.cls) == short]

    def by_name(self, short, name, key="name"):
        hits = [o for o in self.objects(short) if self.d(o.members.get(key)) == name]
        if len(hits) != 1:
            raise KeyError(f"{short} named {name!r}: {len(hits)} matches")
        return hits[0]

    def _splice(self, start, end, new):
        for s, e, _ in self.edits:
            if start < e and s < end:
                raise ValueError("overlapping edit")
        self.edits.append((start, end, new))

    def set_scalar(self, obj, member, value):
        """A primitive member (int, float, bool) stored inline."""
        start, end = obj.spans[member]
        slot = next(s for s in self.r.slots if s.start == start and s.end == end)
        fmt = {"int32": "<i", "int16": "<h", "int64": "<q", "double": "<d", "single": "<f",
               "bool": "<?", "byte": "<B", "timespan": "<q", "datetime": "<q", "uint16": "<H",
               "uint32": "<I", "uint64": "<Q", "sbyte": "<b"}[slot.kind]
        self._splice(start, end, struct.pack(fmt, value))

    def set_enum(self, obj, member, value):
        """An enum member: an inline value-type object whose only field is value__."""
        e = self.d(obj.members[member])
        self.set_scalar(e, "value__", value)

    def set_string(self, obj, member, text):
        """Point a string member at `text`: reuse an existing string object if one holds the
        same text (so shared names stay shared), otherwise write a new string object. The
        string object the member pointed at before is left untouched, since other members may
        reference it."""
        start, end = obj.spans[member]
        existing = [i for i, v in self.r.objects.items() if isinstance(v, str) and v == text]
        if existing:
            new = b"\x09" + struct.pack("<i", existing[0])
        else:
            new = b"\x06" + struct.pack("<i", self.next_id) + lps(text); self.next_id += 1
        if not isinstance(obj.members[member], nrbf.Ref):
            # This member DEFINES a string object that other members may reference. NRBF allows
            # forward references, so move the definition into one referencing member first.
            sid = struct.unpack_from("<i", self.data, start + 1)[0]
            holder = self._ref_holder(sid)
            if holder is not None:
                hobj, hmember = holder
                hs, he = hobj.spans[hmember]
                self._splice(hs, he, self.data[start:end])
            elif self._referenced(sid):
                raise ValueError(f"{member}: string #{sid} is referenced from an array; cannot move it")
        self._splice(start, end, new)

    def _ref_holder(self, oid):
        """An object member holding a plain reference to object `oid`, if any."""
        for o in self.r.objects.values():
            if isinstance(o, nrbf.Obj):
                for k, v in o.members.items():
                    if isinstance(v, nrbf.Ref) and v.id == oid and k in o.spans:
                        s, e = o.spans[k]
                        if e - s == 5 and self.data[s] == 9 and not any(s < ee and ss < e for ss, ee, _ in self.edits):
                            return o, k
        return None

    def _referenced(self, oid):
        for o in self.r.objects.values():
            if isinstance(o, nrbf.Obj):
                for v in o.members.values():
                    if isinstance(v, nrbf.Ref) and v.id == oid:
                        return True
            elif isinstance(o, list):
                if any(isinstance(v, nrbf.Ref) and v.id == oid for v in o):
                    return True
        return False

    def save(self, path):
        b = bytearray(self.data)
        for start, end, new in sorted(self.edits, reverse=True):
            b[start:end] = new
        open(path, "wb").write(bytes(b))
        nrbf.Reader(bytes(b)).read()          # must still parse to the end
        return path

    # ---- protocol level ---------------------------------------------------
    def rename(self, name):
        self.set_string(self.r.objects[self.r.root_id], "name", name)

    def timer_ms(self, label, ms):
        """Timer duration in ms (`period`), e.g. the 7000 ms door window. The unit's `interval`
        field is NOT the duration (1 in the nose-poke design, 7 in place learning, both doors
        measured closing at 7 s), so it is left as the template has it."""
        t = [o for o in self.objects("TimerUnit") if self.d(o.members.get("Unit+text")) == label
             or self.d(o.members.get("text")) == label]
        if len(t) != 1:
            raise KeyError(f"timer {label!r}: {len(t)} matches")
        self.set_scalar(t[0], "period", int(ms))

    def gate_probability(self, pct, index=0):
        self.set_scalar(self.objects("GateUnit")[index], "probability", int(pct))

    def cluster(self, name, corners=None, sides=None, link=None):
        """corners '+---' (corner 1..4), sides '++------' (sides 1..8); +1 correct, -1 incorrect,
        0 neutral. Sides default to each corner's condition on both of its sides."""
        c = self.by_name("Cluster", name)
        code = {"+": 1, "-": -1, "0": 0}
        if corners:
            for obj, ch in zip(self.d(c.members["corners"]), corners):
                self.set_enum(self.d(obj), "Condition", code[ch])
            sides = sides or "".join(ch * 2 for ch in corners)
        if sides:
            for obj, ch in zip(self.d(c.members["sides"]), sides):
                self.set_enum(self.d(obj), "Condition", code[ch])
        if link:
            self.by_name("Cluster", link)               # target must exist
            self.set_string(c, "link", link)

    def day_pattern(self, name, days=None, link=None):
        p = self.by_name("DayPattern", name)
        if days is not None:
            self.set_scalar(p, "iterations", int(days))  # 0 = repeat forever
        if link:
            self.by_name("DayPattern", link)
            self.set_string(p, "link", link)

    def schedule_time(self, pattern, hhmm, index=0, kind="clusterActions"):
        p = self.by_name("DayPattern", pattern)
        items = self.d(self.d(self.d(p.members[kind]).members["Collection`1+items"]).members["_items"])
        acts = [self.d(a) for a in items if isinstance(self.d(a), nrbf.Obj)]
        h, m = map(int, hhmm.split(":"))
        self.set_scalar(acts[index], "time", (h * 3600 + m * 60) * 10_000_000)

    def clear_actions(self, pattern, kind="clusterActions"):
        """Remove every scheduled action of one kind from a day pattern, e.g. the daily
        cluster switch in a 'Hold' pattern that silently re-reversed the August batch."""
        p = self.by_name("DayPattern", pattern)
        lst = self.d(self.d(p.members[kind]).members["Collection`1+items"])
        arr_ref = lst.members["_items"]
        aid = arr_ref.id if isinstance(arr_ref, nrbf.Ref) else None
        if aid is None:
            raise ValueError("action array is not a referenced array; unsupported layout")
        for start, end, idx in self.r.elem_spans.get(aid, []):
            if self.data[start] not in (10, 13, 14):          # a real element, not null(s)
                self._splice(start, end, b"\x0a")
        self.set_scalar(lst, "_size", 0)

    def animal(self, name, group=None, cluster=None):
        a = self.by_name("Animal", name)
        if group:
            self.by_name("Group", group)
            self.set_string(a, "groupName", group)
        if cluster:
            self.by_name("Cluster", cluster)
            self.set_string(a, "clusterName", cluster)
