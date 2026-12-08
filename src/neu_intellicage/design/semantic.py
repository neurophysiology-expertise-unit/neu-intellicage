"""Semantic view of an IntelliCage Designer .experiment: units, wiring, schedules, groups.

Drops the editor's drawing state (fonts, colours, positions, GUIDs) and keeps what the
controller executes: per module, each unit's parameters and the connections between unit
ports; clusters (corner/side assignments); day patterns; groups and cage states.
"""
import json
import re
import sys

from . import nrbf

GUI = re.compile(r"(Entity\+|font|Font|mUID|[Cc]olor|[Ll]ocation|[Pp]oint|[Ss]ize|isSelected|isHovered|"
                 r"[Pp]ainter|[Ll]ayer|OnMouse|OnItem|OnClear|recalculate|penWidth|isReset|mShowLabel|"
                 r"connectionShift|adjacentPoint|Shift|rectangle|Rectangle|bounds|Bounds|mRest|arrowOffset|"
                 r"lineWidth|insertionPoints|showEndsLabel|tracker|Tracker|mTextColor|zoom|Zoom|"
                 r"mVisible|mLocked|mOpacity|ConnectionWeight|ConnectionEnds|DashStyle|weight|ends)")


def deref(r, x):
    while isinstance(x, nrbf.Ref):
        x = r.objects.get(x.id)
    return x


def short(cls):
    return cls.split(",")[0].split("[")[0].split(".")[-1]


def val(r, v, depth=0):
    """Compact value: scalars as-is, enums/simple objects flattened, units by name."""
    if isinstance(v, nrbf.Ref):
        v = r.objects.get(v.id)
    if isinstance(v, nrbf.Obj):
        c = short(v.cls)
        if "value__" in v.members and len(v.members) == 1:   # .NET enum
            return f"{c}:{v.members['value__']}"
        if ".Modules.Units." in v.cls:
            return f"<unit {c}#{v.id}>"
        if c == "Guid":
            return "<guid>"
        if depth > 3:
            return f"<{c}#{v.id}>"
        return {"$": c, **{k: val(r, x, depth + 1) for k, x in v.members.items()
                           if not GUI.search(k) and "Connector" not in short(getattr(r.objects.get(x.id), 'cls', '') if isinstance(x, nrbf.Ref) else '')}}
    if isinstance(v, list):
        return [val(r, x, depth + 1) for x in v][:50]
    if isinstance(v, nrbf.Null):
        return None
    return v


def unit_params(r, u):
    out = {}
    for k, x in u.members.items():
        if GUI.search(k) or k.startswith("connector") or k in ("connectors", "text", "name"):
            continue
        tgt = r.objects.get(x.id) if isinstance(x, nrbf.Ref) else x
        if isinstance(tgt, nrbf.Obj) and short(tgt.cls) in ("Connector", "ConnectorCollection", "Module"):
            continue
        out[k.replace("k__BackingField", "").strip("<>")] = val(r, x)
    return out


def connector_owner(r, cid):
    c = r.objects[cid]
    u = c.members.get("unitObject")
    u = r.objects.get(u.id) if isinstance(u, nrbf.Ref) else u
    return (f"{short(u.cls)}#{u.id}" if isinstance(u, nrbf.Obj) else "?"), deref(r, c.members.get("text"))


def semantic(path):
    r, _ = nrbf.load(path)
    root = r.objects[r.root_id]
    units = {o.id: o for o in r.objects.values()
             if isinstance(o, nrbf.Obj) and ".Modules.Units." in o.cls}
    # which module owns each unit: walk each Module object's reachable graph
    modules = [o for o in r.objects.values() if isinstance(o, nrbf.Obj) and short(o.cls) == "Module"]
    owner = {}
    for m in modules:
        stack, seen = [m.id], set()
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            o = r.objects.get(i)
            if isinstance(o, nrbf.Obj):
                if i != m.id and short(o.cls) == "Module":
                    continue
                if i in units:
                    owner.setdefault(i, deref(r, m.members.get("name")))
                for x in o.members.values():
                    for y in (x if isinstance(x, list) else [x]):
                        if isinstance(y, nrbf.Ref):
                            stack.append(y.id)
                        elif isinstance(y, nrbf.Obj):
                            stack.append(y.id)
            elif isinstance(o, list):
                for y in o:
                    if isinstance(y, (nrbf.Ref, nrbf.Obj)):
                        stack.append(y.id)
    conns = []
    for o in r.objects.values():
        if isinstance(o, nrbf.Obj) and short(o.cls) == "Connection" and ".Modules." in o.cls:
            f, t = o.members.get("mFrom"), o.members.get("mTo")
            fid = f.id if isinstance(f, (nrbf.Ref, nrbf.Obj)) else None
            tid = t.id if isinstance(t, (nrbf.Ref, nrbf.Obj)) else None
            if fid in r.objects and tid in r.objects:
                fu, fp = connector_owner(r, fid)
                tu, tp = connector_owner(r, tid)
                conns.append({"from": f"{fu}.{fp}", "to": f"{tu}.{tp}"})
    out = {
        "name": deref(r, root.members.get("name")), "author": deref(r, root.members.get("author")),
        "designer": root.members.get("<ModifiedUsingDesignerVersion>k__BackingField"),
        "modules": {},
    }
    for uid, u in sorted(units.items()):
        mod = owner.get(uid, "?")
        out["modules"].setdefault(mod, {"units": {}, "connections": []})
        label = deref(r, u.members.get("text")) or deref(r, u.members.get("name"))
        out["modules"][mod]["units"][f"{short(u.cls)}#{uid}"] = {"label": label, **unit_params(r, u)}
    for c in conns:
        uid = int(c["from"].split("#")[1].split(".")[0])
        out["modules"].setdefault(owner.get(uid, "?"), {"units": {}, "connections": []})["connections"].append(c)
    for k in ("groups", "clusters", "dayPatterns", "cageStates", "options"):
        out[k] = val(r, root.members.get(k))
    return out


if __name__ == "__main__":
    print(json.dumps(semantic(sys.argv[1]), indent=1, default=str))
