# IntelliCage Designer `.experiment` files

IntelliCage Designer 3.8.4 saves a design with .NET `BinaryFormatter` (MS-NRBF). This package
reads one (`nrbf.py`), prints the parts the controller executes (`describe.py`,
`neu-intellicage describe-design FILE`), and writes new designs by editing a template
(`editor.Design`). An unedited save is byte-identical to its template (tested on every design
in the Verstreken library).

## What a design contains

| Part | Meaning | Checked against the recorded data |
|---|---|---|
| **Modules** | One small program per animal group: *units* wired port to port. | Door timing in `Output.txt` (SetDoor) matches the wiring below. |
| **Clusters** | A corner/side condition map (+1 correct, -1 incorrect, 0 neutral) and a `link` to another cluster. | Equals `CornerCondition` in `Visits.txt`. |
| **Animals** | Name, transponder tag, group, start cluster (`clusterName`). | Each mouse's first rewarded corner. |
| **Day patterns** | Schedule blocks: `iterations` days (0 = forever), then `link` to the next block; actions fire at a time of day **on every day of the block**. | Aug 2026: "Hold" re-flipped the reversal at 00:00 on its first day. |

Units seen in the library: Visit (Correct/Any Start/End), Nosepoke (Correct/Any On), Door
(Open/Close), Timer (`period` ms; `interval` is *not* the duration), Gate (one-shot or
`probability`), LED (`led1..3` colour), ClusterSelector (`selectionMode` 1 = go to the linked
cluster), TTLActor, Time. **No air-puff, second-bottle or delay unit exists in any saved design.**

## Wiring of the tasks in the library

- **Nose-poke (S2):** Nosepoke.Any On → Door.Open + Timer(7000 ms) → Door.Close. Every poke restarts the timer.
- **Place learning (S3/S4):** Nosepoke.Correct On → Gate (closes itself; resets each visit) → Door.Open + Timer(7000) → Door.Close; Visit.Any End → Door.Close. Clusters link to the opposite corner for reversal.
- **Patrolling (S5):** as place learning, plus Visit.Correct End → ClusterSelector(mode 1), clusters linked clockwise (Corner 1 → 2 → 3 → 4 → 1), and an LED on during correct visits.

## Editing (template only)

```python
from neu_intellicage.design import Design
d = Design("260814_verstreken_Place Learning.experiment")
d.rename("Serial reversal every 3 days")
d.day_pattern("Initial", days=2, link="Reversal")   # quiet days
d.day_pattern("Reversal", days=1, link="Initial")   # one day that flips at 00:01
d.save("serial_reversal.experiment")
```

Available edits: `rename`, `timer_ms`, `gate_probability`, `cluster(name, corners, sides, link)`,
`day_pattern(name, days, link)`, `schedule_time`, `clear_actions`, `animal(name, group, cluster)`.
New structure (another unit, connection, cluster or group) is not supported: start from a
template that has it, saved once in Designer. A generated design carries the template's animal
transponder tags: keep it out of git.

**Not yet validated on the controller.** Open each generated file in IntelliCage Designer and run
a dry session before using it with animals.
