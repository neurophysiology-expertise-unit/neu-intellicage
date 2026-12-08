"""Human-readable protocol card for an IntelliCage .experiment file."""
import sys

from . import nrbf
from . import semantic as S

COND = {1: "+", -1: "-", 0: "0"}


def enum(r, x):
    x = S.deref(r, x)
    return x.members.get("value__") if isinstance(x, nrbf.Obj) else x


def ticks(t):
    s = t / 1e7
    return f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:04.1f}"


def card(path):
    r, _ = nrbf.load(path)
    d = lambda x: S.deref(r, x)
    sem = S.semantic(path)
    out = [f"# {path.split('/')[-1]}", f"name: {sem['name']!r}  author: {sem['author']}  designer: {sem['designer']}"]
    for mod, m in sem["modules"].items():
        out.append(f"## module {mod}")
        for u, p in m["units"].items():
            keep = {k: v for k, v in p.items() if not k.startswith("Unit+") and k not in
                    ("label", "category", "canMove", "singular", "isResizable", "isTimer")}
            out.append(f"  {u:<28} {p.get('label')!s:<18} {keep}")
        for c in m["connections"]:
            out.append(f"    {c['from']}  ->  {c['to']}")
    out.append("## clusters (corner 1-4 | sides 1-8; + correct, - incorrect, 0 neutral)")
    for o in r.objects.values():
        if isinstance(o, nrbf.Obj) and S.short(o.cls) == "Cluster":
            cs = "".join(COND.get(enum(r, d(c).members.get("Condition")), "?") for c in d(o.members["corners"]))
            ss = "".join(COND.get(enum(r, d(c).members.get("Condition")), "?") for c in d(o.members["sides"]))
            out.append(f"  {d(o.members['name']):<14} corners {cs}  sides {ss}  -> link {d(o.members['link'])}")
    out.append("## day patterns")
    for o in r.objects.values():
        if isinstance(o, nrbf.Obj) and S.short(o.cls) == "DayPattern":
            acts = []
            for k in ("clusterActions", "moduleActions", "cageStateActions"):
                items = d(d(d(o.members[k]).members["Collection`1+items"]).members["_items"])
                for a in items:
                    a = d(a)
                    if isinstance(a, nrbf.Obj):
                        acts.append(f"{k[:-7]}@{ticks(a.members.get('time', 0))} " +
                                    " ".join(f"{kk}={S.val(r, vv)}" for kk, vv in a.members.items() if kk != "time"))
            it = o.members.get("iterations")
            out.append(f"  {d(o.members['name']):<12} days={'forever' if it == 0 else it:<7} then -> {d(o.members.get('link'))}   {acts}")
    out.append("## animals (group, start cluster)")
    rows = []
    for o in r.objects.values():
        if isinstance(o, nrbf.Obj) and S.short(o.cls) == "Animal":
            rows.append(f"{d(o.members.get('name'))}: {d(o.members.get('groupName'))}/{d(o.members.get('clusterName'))}")
    out.append("  " + "; ".join(sorted(rows)))
    return "\n".join(out)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(card(p)); print()
