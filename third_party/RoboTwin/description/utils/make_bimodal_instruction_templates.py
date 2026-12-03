"""Write description/task_instruction/<variant>.json for the bimodal variants (six from 2026-11-01, nine from 2026-12-02).

Rules (notes/robotwin-bimodal-tasks.md §1.2): placeholders are exactly the keys the variant puts in
info["info"]; no arm placeholder, no "left"/"right", no wording that fixes an order or a side.
Where the base templates are already neutral they are reused (filtered), so the language distribution
stays close to the base set.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1])  # third_party/RoboTwin
SRC = ROOT / "description/task_instruction"
# (?-i:...) keeps the arm-placeholder test case-sensitive: {a} is an arm, {A} an object
BANNED = re.compile(r"(?-i:\{[a-z]\})|\bleft\b|\bright\b|\bbeside\b|\bfirst\b|\bthen\b|\bsequential|one by one|\bbefore\b|\bafter\b|\bhand ?over\b|\bpass\b", re.I)


def load(name):
    return json.load(open(SRC / f"{name}.json"))


def keep(templates, keys):
    out = []
    for t in templates:
        if BANNED.search(t):
            continue
        if set(re.findall(r"\{([^}]+)\}", t)) != set(keys):
            continue
        if t not in out:
            out.append(t)
    return out


def write(name, full, schema, seen, unseen, pref="num of words should not exceed 15"):
    assert seen and unseen, name
    for t in seen + unseen:
        assert not BANNED.search(t), (name, t)
    json.dump({"full_description": full, "schema": schema, "preference": pref, "seen": seen, "unseen": unseen},
              open(SRC / f"{name}.json", "w"), indent=4, ensure_ascii=False)
    print(f"{name}: {len(seen)} seen, {len(unseen)} unseen")


# 1. click_bell_either: {A} = bell. Reuse the base templates that do not name an arm.
b = load("click_bell")
write("click_bell_either", "click the bell's top center on the table with either arm",
      "{A} notifies the bell", keep(b["seen"], ["A"]) + [
          "Press the top of {A}.", "Ring {A} by pressing its top center.", "Tap {A} once on its top center.",
          "Push down on the center of {A}.", "Press {A} on the table.", "Press the top center of {A}.",
          "Click {A}.", "Press {A} once.", "Push the button on top of {A}.", "Tap {A}.", "Press down on {A}."],
      keep(b["unseen"], ["A"]) + ["Ring {A} on the table.", "Press down on {A}'s top.",
                                  "Tap the top center of {A} once.", "Push down on {A}."],
      pref="num of words should not exceed 10")

# 2. put_two_bottles_dustbin: {A}, {B} = the two bottles (named by model id, never by order), {C} = dustbin.
seen2 = [
    "Put {A} and {B} into {C}.", "Put {B} and {A} into {C}.", "Move both {A} and {B} into {C}.",
    "Drop {A} and {B} into {C}.", "Drop {B} and {A} into {C}.", "Throw {A} and {B} away into {C}.",
    "Use the arm to put {A} and {B} into {C}.", "Place {B} and {A} inside {C}.", "Place {A} and {B} inside {C}.",
    "Pick up {A} and {B} and drop them into {C}.", "Pick up {B} and {A} and drop them into {C}.",
    "Clear {A} and {B} from the table into {C}.", "Transfer {A} and {B} into {C} on the table's edge.",
    "Put both bottles, {A} and {B}, into {C}.", "Put both bottles, {B} and {A}, into {C}.",
    "Dispose of {A} and {B} in {C}.", "Dispose of {B} and {A} in {C}.", "Get {A} and {B} into {C}.",
    "Use the arm to move {B} and {A} into {C}.", "Grab {A} and {B} and put them in {C}.",
    "Grab {B} and {A} and put them in {C}.", "Carry {A} and {B} to {C} and let them go.",
    "Carry {B} and {A} to {C} and let them go.", "Take {A} and {B} off the table and into {C}.",
    "Take {B} and {A} off the table and into {C}.", "Bin {A} and {B} in {C}.", "Bin {B} and {A} in {C}.",
    "Move the two bottles {A} and {B} into {C}.", "Move the two bottles {B} and {A} into {C}.",
    "Put {A} together with {B} into {C}.",
]
unseen2 = [
    "Toss {A} and {B} into {C}.", "Toss {B} and {A} into {C}.", "Put the bottles {A} and {B} in {C}.",
    "Use the arm to drop {A} and {B} into {C}.", "Place both {A} and {B} in {C}.", "Place both {B} and {A} in {C}.",
    "Remove {A} and {B} from the table into {C}.", "Get rid of {A} and {B} by putting them in {C}.",
]
write("put_two_bottles_dustbin", "use the arm to put the two bottles into the dustbin at the edge of the table",
      "{A} notifies one bottle, {B} notifies the other bottle, {C} notifies the dustbin", seen2, unseen2)

# 3. place_empty_cup_sides: the base templates name no arm and no side; reuse them whole.
c = load("place_empty_cup")
write("place_empty_cup_sides", "use an arm to place the empty cup on the coaster, grasping it from either side",
      c["schema"], keep(c["seen"], ["A", "B"]), keep(c["unseen"], ["A", "B"]), pref=c["preference"])

# 4. handover_block_or_direct: no placeholders (as the base); no arm, no hand-over wording.
seen4 = [
    "Put the red block on the blue pad.", "Place the red block onto the blue pad.", "Move the red block to the blue pad.",
    "Pick up the red block and set it on the blue pad.", "Set the red block down on the blue pad.",
    "Bring the red block to the blue pad.", "Relocate the red block onto the blue pad.",
    "Grab the red block and put it on the blue pad.", "Lift the red block and place it on the blue pad.",
    "Take the red block to the blue pad and release it.", "Stand the red block on the blue pad.",
    "Get the red block onto the blue pad.", "Carry the red block over to the blue pad.",
    "Position the red block on the blue pad.", "Put the block on the pad.", "Place the block onto the pad.",
    "Move the block over to the pad.", "Pick the red block up and put it down on the blue pad.",
    "The red block goes on the blue pad.", "Deliver the red block to the blue pad.",
    "Transport the red block onto the blue pad.", "Set the block upright on the blue pad.",
    "Pick up the block and place it on the blue pad.", "Grasp the red block and set it onto the pad.",
    "Place the red block squarely on the blue pad.", "Rest the red block on the blue pad.",
    "Move the red block from the table onto the blue pad.", "Lift the block off the table and onto the pad.",
    "Put the red block down on the blue pad.", "Take the red block and place it on the blue pad.",
]
unseen4 = [
    "Place the red block on the blue pad.", "Put the block onto the blue pad.", "Move the red block onto the pad.",
    "Set the red block onto the blue pad.", "Pick up the red block and place it on the pad.",
    "Bring the block to the blue pad and set it down.", "Get the red block on the blue pad.",
    "Carry the red block to the pad.",
]
write("handover_block_or_direct", "move the red block from the table onto the blue pad", "", seen4, unseen4)

# 5. move_can_pot_sides: {A} = pot, {B} = can; "next to" / "near" cover both goals.
m = load("move_can_pot")
seen5 = keep(m["seen"], ["A", "B"]) + [
    "Move {B} next to {A}.", "Put {B} close to {A}.", "Place {B} near {A}.", "Pick up {B} and set it down by {A}.",
    "Bring {B} over to {A}.", "Set {B} down next to {A}.", "Grab {B} and put it near {A}.",
    "Relocate {B} so that it sits by {A}.", "Move {B} so it ends up by {A}.", "Carry {B} to {A} and put it down.",
    "Lift {B} and place it close to {A}.", "Put {B} down near {A}.", "Position {B} next to {A}.",
    "Take {B} and set it beside the base of {A}.".replace("beside", "alongside"), "Move {B} over by {A}.",
    "Place {B} adjacent to {A}.", "Pick {B} up and leave it next to {A}.", "Get {B} next to {A}.",
    "Shift {B} so it stands near {A}.", "Transfer {B} to a spot next to {A}.",
]
unseen5 = keep(m["unseen"], ["A", "B"]) + [
    "Put {B} next to {A}.", "Move {B} near {A}.", "Set {B} close to {A}.", "Pick up {B} and place it by {A}.",
    "Bring {B} next to {A}.", "Place {B} directly next to {A}.",
]
write("move_can_pot_sides", "pick up the can and put it down next to the pot, on either free side",
      "{A} notifies the pot, {B} notifies the can", seen5, unseen5)

# 6. blocks_ranking_rgb_anyorder: {A} red, {B} green, {C} blue; the goal row only, no time order.
seen6 = [
    "Arrange {A}, {B} and {C} in a row from left to right.".replace("left to right", "the far side of the table to the near side"),
]
seen6 = [
    "Arrange {A}, {B} and {C} in a row, {A} on the far end, {B} in the middle, {C} at the other end.",
    "Line up {A}, {B} and {C} in a row in that spatial order.", "Sort {A}, {B} and {C} into a row.",
    "Put {A}, {B} and {C} side by side in a row.", "Make a row of {A}, {B} and {C}.",
    "Place {A}, {B} and {C} in a line, {B} between {A} and {C}.", "Rank {A}, {B} and {C} in a row by color.",
    "Set {A}, {B} and {C} down in a row with {B} in the middle.", "Form a row out of {A}, {B} and {C}.",
    "Organize {A}, {B} and {C} into a neat row.", "Align {A}, {B} and {C} in a straight row.",
    "Order the blocks in a row: {A}, {B}, {C}.", "Put the three blocks {A}, {B} and {C} in a row.",
    "Arrange the blocks so {A}, {B} and {C} sit in a row.", "Lay out {A}, {B} and {C} in a row on the table.",
    "Build a row with {A} at one end, {B} in the middle and {C} at the other end.",
    "Line the blocks up in a row: {A}, {B}, {C}.", "Position {A}, {B} and {C} in a single row.",
    "Rank the blocks {A}, {B} and {C} in a row.", "Set up {A}, {B} and {C} as a row with {B} in the center.",
    "Move {A}, {B} and {C} into a row.", "Sort the blocks into the row {A}, {B}, {C}.",
    "Arrange {A}, {B}, {C} in a row by color.", "Place {A}, {B} and {C} next to each other in a row.",
    "Create a row of blocks: {A}, {B}, {C}.", "Put {A}, {B} and {C} in a row with {B} in the middle.",
    "Make the blocks form a row, {A}, {B}, {C}.", "Rank {A}, {B}, {C} side by side.",
    "Line up the three blocks as {A}, {B}, {C}.", "Arrange the three blocks in a row ranked {A}, {B}, {C}.",
]
unseen6 = [
    "Arrange {A}, {B} and {C} in a row.", "Put {A}, {B} and {C} in a line with {B} in the middle.",
    "Sort {A}, {B}, {C} into a row.", "Line up {A}, {B} and {C}.", "Rank the blocks in a row: {A}, {B}, {C}.",
    "Place the blocks in a row as {A}, {B}, {C}.", "Make a row from {A}, {B} and {C}.",
    "Set {A}, {B} and {C} in a row.",
]
write("blocks_ranking_rgb_anyorder", "arrange the red, green and blue blocks in a row (red, green, blue), in any order of placement",
      "{A} notifies the red block, {B} notifies the green block, {C} notifies the blue block", seen6, unseen6,
      pref="num of words should not exceed 20")

# ---- Second batch (2026-12-02): nine variants ----

# 7-9. "Which arm places first" variants. The branch is the placing order, so besides BANNED this drops the base
# templates that fix an order without a banned word ("repeat for {C}", "follow with", "Grab {A}, grab {C}") and any
# left/right substring that \bleft\b misses ("tips leftward": the base shoe data says "left" in every episode and
# always places the left shoe first). New templates name the two objects in both orders.
ORDER_OR_SIDE = re.compile(r"left|right|repeat|follow|same for|similarly|one at a time|begin with|finish with|"
                           r"without delay|\{A\}, (?:grab|grasp|pick|take|lift)\b|\{A\}, \{C\}", re.I)


def keep_unordered(templates, keys):
    return [t for t in keep(templates, keys) if not ORDER_OR_SIDE.search(t)]


# 7. place_burger_fries_anyorder: {A} = hamburger, {B} = tray, {C} = french fries.
f = load("place_burger_fries")
seen7 = keep_unordered(f["seen"], ["A", "B", "C"]) + [
    "Use both arms to move {C} and {A} to {B}.", "Put {C} and {A} on {B} using both arms.",
    "Place {C} and {A} onto {B}.", "Set {C} and {A} down on {B}.", "Move {C} and {A} onto {B} with both arms.",
    "Using dual arms, put {C} and {A} on {B}.", "Pick up {C} and {A} and set them on {B}.",
    "Grab {C} and {A} and position them on {B}.", "Take {C} and {A} to {B} and set them there.",
    "Put both {C} and {A} onto {B}.", "Lift {C} and {A} and place them on {B}.",
    "Serve {A} and {C} on {B}.", "Serve {C} and {A} on {B}.",
]
unseen7 = keep_unordered(f["unseen"], ["A", "B", "C"]) + [
    "Put {C} and {A} onto {B}.", "Use both arms to set {C} and {A} on {B}.", "Pick {C} and {A}, place them on {B}.",
    "Arrange {A} and {C} on {B}.",
]
write("place_burger_fries_anyorder",
      "use both arms to pick up the hamburger and the french fries and put them onto the tray, placing them in either order",
      "{A} notifies the hamburger, {B} notifies the tray, {C} notifies the french fries", seen7, unseen7,
      pref=f["preference"])

# 8. place_cans_plasticbox_anyorder: {A}, {C} = the two cans (never named by side), {B} = plastic box.
c = load("place_cans_plasticbox")
seen8 = keep_unordered(c["seen"], ["A", "B", "C"]) + [
    "Use both arms to move {C} and {A} into {B}.", "Place {C} and {A} into {B} using both arms.",
    "Put {C} and {A} in {B}.", "Put {A} and {C} in {B}.", "Drop {C} and {A} into {B} with both arms.",
    "Transfer {C} and {A} into {B} using dual arms.", "Pick up {C} and {A} and put them in {B}.",
    "Put both {A} and {C} inside {B}.", "Put both {C} and {A} inside {B}.", "Lift {C} and {A} and set them in {B}.",
    "Store {A} and {C} in {B}.", "Store {C} and {A} in {B}.",
]
unseen8 = keep_unordered(c["unseen"], ["A", "B", "C"]) + [
    "Grab {C} and {A} and place them in {B}.", "Put {C} and {A} into {B} with both arms.",
    "Place both {A} and {C} in {B}.", "Move {C} and {A} into {B}.", "Use both arms to put {A} and {C} in {B}.",
]
write("place_cans_plasticbox_anyorder",
      "use both arms to pick up the two cans and put them into the plastic box, placing them in either order",
      "{A} notifies one can, {B} notifies the plastic box, {C} notifies the other can", seen8, unseen8,
      pref=c["preference"])

# 9. place_dual_shoes_anyorder: {A} = one shoe (the pair is the same model), {B} = shoe box. Every base template
# says "left" (tips to the left), so the orientation is worded as "tips facing the same way" / "aligned".
s = load("place_dual_shoes")
seen9 = keep_unordered(s["seen"], ["A", "B"]) + [
    "Put two {A} into {B}, tips pointing the same way.", "Pick up two {A} and set them in {B}, toes aligned.",
    "Place a pair of {A} in {B}, tips facing the same way.", "Use both arms to put two {A} into {B}, tips aligned.",
    "Move two {A} into {B}, toes pointing the same direction.", "Grab both {A} and put them into {B}, tips aligned.",
    "Set two {A} in {B} side by side, toes facing one way.", "Put a pair of {A} into {B}, tips facing one direction.",
    "Lift two {A} and lay them in {B}, tips aligned.", "Place two {A} neatly in {B}, toes pointing the same way.",
    "Use both arms to place a pair of {A} in {B}, tips aligned.", "Put both {A} in {B}, toes the same way.",
    "Transfer two {A} into {B}, tips facing one direction.", "Store a pair of {A} in {B}, tips aligned.",
    "Pack two {A} into {B} with their tips facing the same way.", "Pick up both {A} and place them in {B}, toes aligned.",
    "Arrange two {A} in {B} side by side, tips the same way.", "Lay a pair of {A} in {B}, toes pointing one way.",
    "With both arms, move two {A} into {B}, tips aligned.", "Grab two {A} and set them in {B}, tips facing the same way.",
    "Put two {A} lengthwise into {B}, tips facing the same way.", "Drop a pair of {A} into {B}, toes aligned.",
    "Place both {A} into {B} side by side, tips aligned.", "Collect two {A} and put them in {B}, toes aligned.",
]
unseen9 = keep_unordered(s["unseen"], ["A", "B"]) + [
    "Put a pair of {A} in {B}, toes facing the same way.", "Place two {A} into {B}, tips aligned.",
    "Use both arms to set two {A} in {B}, toes aligned.", "Move both {A} into {B}, tips pointing one way.",
    "Grab two {A} and lay them in {B}, toes the same way.", "Pick up a pair of {A} and place them in {B}, tips aligned.",
    "Set two {A} side by side in {B}, tips facing one way.", "Store both {A} in {B}, toes pointing the same direction.",
]
write("place_dual_shoes_anyorder",
      "use both arms to pick up the two shoes and put them in the shoebox, tips facing the same way, placing them in either order",
      "{A} notifies one shoe (use 'two {A}' or 'a pair of {A}'), {B} notifies the shoebox", seen9, unseen9)

# 10. place_a2b_either: {A} = the object moved, {B} = the reference object. The side of B is the branch, so the
# wording says "next to" / "by" / "alongside" and never a side. Every base template names the side (keep() would only
# pass "Shift {A} leftward to the side of {B}", which \bleft\b misses), so all templates are new; the substring
# test below also catches "leftward" / "rightward" / "upright".
SIDE = re.compile(r"left|right|beside", re.I)
seen10 = [
    "Place {A} next to {B}.", "Put {A} next to {B}.", "Move {A} next to {B}.", "Set {A} down next to {B}.",
    "Pick up {A} and place it next to {B}.", "Grab {A} and set it next to {B}.", "Position {A} next to {B}.",
    "Put {A} by {B}.", "Place {A} by {B}.", "Move {A} over by {B}.", "Set {A} down by {B}.",
    "Place {A} alongside {B}.", "Move {A} alongside {B}.", "Set {A} on one side of {B}.",
    "Put {A} at the side of {B}.", "Place {A} close to {B}.", "Bring {A} over next to {B}.",
    "Grab {A} and put it by {B}.", "Lift {A} and set it down next to {B}.", "Pick {A} up and leave it next to {B}.",
    "Place {A} adjacent to {B}.", "Move {A} so it sits next to {B}.", "Set {A} next to {B} on the table.",
    "Carry {A} over and place it by {B}.", "Get {A} next to {B}.", "Relocate {A} to a spot next to {B}.",
    "Shift {A} over to sit by {B}.", "Take {A} and place it near {B}.", "Put {A} level with {B}, next to it.",
    "Use one arm to put {A} next to {B}.",
]
unseen10 = [
    "Set {A} next to {B}.", "Move {A} near {B}.", "Place {A} at {B}'s side.", "Pick up {A} and put it by {B}.",
    "Bring {A} next to {B}.", "Put {A} close to {B}.", "Place {A} directly next to {B}.",
    "Grab {A} and place it alongside {B}.",
]
assert not any(SIDE.search(t) for t in seen10 + unseen10)
write("place_a2b_either", "use the appropriate arm to place object A next to object B, on either side of it",
      "{A} notifies the object A, {B} notifies the object B", seen10, unseen10, pref="num of words should not exceed 10")

# 11. handover_mic_either: {A} = microphone. The grasping arm is the coin, so no arm placeholder ({a}, {b}) and no
# side. The handover is the task itself, so here, and only here, "hand over" / "pass" are allowed; every other
# BANNED term still applies. keep() and write() read the module-level BANNED, so it is swapped for this block.
BANNED_HANDOVER = re.compile(BANNED.pattern.replace(r"|\bhand ?over\b|\bpass\b", ""), re.I)
assert BANNED_HANDOVER.pattern != BANNED.pattern
h = load("handover_mic")
_banned, BANNED = BANNED, BANNED_HANDOVER
try:
    seen11 = keep(h["seen"], ["A"]) + [
        "Grab {A} with either arm and pass it to the other arm.", "Pick up {A} with one arm and hand it to the other.",
        "Lift {A} with one gripper and give it to the other gripper.", "Hand {A} over from one arm to the other.",
        "Pass {A} between the two arms.", "Pick {A} up and move it into the other gripper.",
    ]
    unseen11 = keep(h["unseen"], ["A"]) + [
        "Use either arm to lift {A} and pass it over.", "Grab {A} and hand it to the other gripper.",
    ]
    assert not any(SIDE.search(t) for t in seen11 + unseen11)
    write("handover_mic_either", "use either arm to grasp the microphone on the table and hand it over to the other arm",
          "{A} notifies the microphone", seen11, unseen11, pref=h["preference"])
    # handover_mic_either_low: the same task with the handover lower (in the head camera's view): same templates
    write("handover_mic_either_low",
          "use either arm to grasp the microphone on the table and hand it over to the other arm",
          "{A} notifies the microphone", seen11, unseen11, pref=h["preference"])
finally:
    BANNED = _banned

# 12. stack_bowls_two_anyorder: {A}, {B} = the two bowls, the same model, so neither name can say which goes at the
# bottom. Base goal statements ("{B} onto {A}", no sequence of grasps) are reused, each with its mirror, so the
# placeholder roles carry nothing; the base's "do {A}, then {B}" templates are left out.
sb2 = load("stack_bowls_two")
swap = lambda t: t.replace("{A}", "{X}").replace("{B}", "{A}").replace("{X}", "{B}")
goal2 = lambda ts: [t for t in keep(ts, ["A", "B"]) if re.fullmatch(r"[^{]*\{B\}[^{]*\{A\}[^{]*", t)]
seen7 = [u for t in goal2(sb2["seen"]) for u in (t, swap(t))] + [
    "Stack {A} and {B} on top of each other.", "Stack {B} and {A} on top of each other.",
    "Put {A} and {B} into a single stack.", "Nest {A} and {B} together.", "Nest {B} and {A} together.",
    "Make one stack out of {A} and {B}.", "Combine {B} and {A} into one stack.",
    "Stack {A} and {B} at the center of the table.", "Stack {A} and {B}, either one at the bottom.",
    "Build a two-bowl stack from {B} and {A}.", "Place {A} and {B} one inside the other.",
    "Bring {A} and {B} together into a stack.", "Stack the bowls {B} and {A} neatly.",
]
unseen7 = [u for t in goal2(sb2["unseen"]) for u in (t, swap(t))] + [
    "Form a stack with {A} and {B}.", "Put {B} and {A} on top of each other.", "Nest {A} and {B} into one stack.",
]
write("stack_bowls_two_anyorder", "stack the two bowls on top of each other, either bowl at the bottom",
      "{A} and {B} notify the two bowls (the same model)", seen7, unseen7, pref=sb2["preference"])

# 13. stack_bowls_three_anyorder: {A} = the bowl model (all three bowls are the same). Base templates kept only
# without size words (the bowls are identical) and without sequence words ("previous", "start with", "the rest").
sb3 = load("stack_bowls_three")
noseq3 = lambda ts: [t for t in keep(ts, ["A"]) if not re.search(
    r"larg|bigg|small|size|order|previous|next|start|finish|step|piece|sequence|bottom|base|foundation|"
    r"\bothers?\b|\brest\b|remaining", t, re.I)]
seen8 = noseq3(sb3["seen"]) + [
    "Stack the three copies of {A} on top of each other.", "Pile up the three copies of {A}.",
    "Nest the three copies of {A} into one stack.", "Gather the three copies of {A} into a single stack.",
    "Make one tower out of the three copies of {A}.", "Stack all bowls identical to {A} into one tower.",
    "Build a stack from the bowls that match {A}.", "Put the bowls like {A} one inside another.",
    "Stack every bowl that looks like {A} at the center.", "Combine the three copies of {A} into a single stack.",
    "Nest all three bowls like {A} together.", "Stack the three bowls like {A} in any order.",
    "Stack the bowls matching {A} into one pile.", "Stack the bowls like {A} into one stack at the center.",
    "Put all three copies of {A} into one nested stack.",
]
unseen8 = noseq3(sb3["unseen"]) + [
    "Pile the three copies of {A} into one stack.", "Stack the bowls like {A} into a single tower.",
    "Nest every bowl like {A} into one stack.", "Put the three copies of {A} on top of each other.",
    "Form one stack from the bowls matching {A}.", "Stack all copies of {A} together.",
    "Nest the three bowls like {A} at the center.", "Stack every copy of {A} into one pile.",
]
write("stack_bowls_three_anyorder", "stack the three bowls on top of each other, in any order",
      "{A} notifies the bowls (all three are the same model)", seen8, unseen8, pref=sb3["preference"])

# 14. blocks_ranking_size_anyorder: {A} large, {B} medium, {C} small; the goal row by size only. Base templates kept
# without "order" / "largest to smallest" and without "Grab/Take {A}, {B}, {C}" (all readable as a placement
# order); new ones list the blocks in other orders too.
bs = load("blocks_ranking_size")
row9 = lambda ts: [t for t in keep(ts, ["A", "B", "C"])
                   if not re.search(r"order|largest to smallest|^(Grab|Take)\b", t, re.I)]
seen9 = row9(bs["seen"]) + [
    "Arrange {A}, {B} and {C} in a row by size, {B} in the middle.", "Make a row of {A}, {B} and {C} sorted by size.",
    "Line up {A}, {B} and {C} by size at the center of the table.", "Put {C}, {A} and {B} in a row by size.",
    "Place {B}, {C} and {A} in a size-sorted row at the center.",
    "Form a row with {A} at one end, {B} in the middle and {C} at the other end.",
    "Sort {A}, {B} and {C} by size into a row.", "Set {C}, {B} and {A} in a row ranked by size.",
    "Move {B}, {A} and {C} to the center and line them up by size.",
    "Build a row of {A}, {B} and {C} with {B} between {A} and {C}.", "Line {C}, {B} and {A} up by size.",
    "Gather {A}, {B} and {C} at the center, ranked by size.", "Lay out {B}, {C} and {A} by size in a straight row.",
    "Align {C}, {A} and {B} in a row according to size.", "Put {A}, {B} and {C} side by side in a row by size.",
    "Center {A}, {B} and {C} and rank them by size in a row.",
]
unseen9 = row9(bs["unseen"]) + [
    "Arrange {A}, {B} and {C} in a row by size.", "Line up {B}, {A} and {C} by size.",
    "Sort {C}, {B} and {A} into a row by size.", "Put {A}, {B} and {C} in a size-ranked row.",
    "Place {C}, {A} and {B} by size at the center.",
]
write("blocks_ranking_size_anyorder",
      "move the three blocks to the center of the table and arrange them in a row by size, in any order of placement",
      "{A} notifies the large block, {B} notifies the medium block, {C} notifies the small block", seen9, unseen9,
      pref=bs["preference"])

# 15. stack_blocks_three_anyorder: {A} red, {B} green, {C} blue; the goal is one stack in any colour order, so no
# template names a block "on" another, and the blocks are listed in all six orders. The base templates all fix the
# order except one unseen template, which is reused.
sk = load("stack_blocks_three")
seen10 = [
    "Stack {A}, {B} and {C} into one tower, in any order.", "Stack {B}, {C} and {A} into a single stack.",
    "Pile {C}, {A} and {B} on top of each other.", "Build a tower out of {A}, {C} and {B}.",
    "Make one stack from {B}, {A} and {C}.", "Put {C}, {B} and {A} on top of each other at the center.",
    "Move {A}, {B} and {C} to the center and stack them in any order.", "Stack {B}, {A} and {C} at the center of the table.",
    "Gather {C}, {A} and {B} into one stack.", "Stack the three blocks {A}, {B} and {C} into one pile.",
    "Combine {A}, {C} and {B} into a single tower.", "Stack {C}, {B} and {A} in any order.",
    "Form a tower with {B}, {C} and {A}.", "Place {A}, {B} and {C} on top of each other, any order.",
    "Bring {B}, {A} and {C} together into one stack.", "Build a three-block stack from {C}, {A} and {B}.",
    "Stack {A}, {C} and {B} at the table's center.", "Pile up {B}, {C} and {A} at the center.",
    "Make a tower of {C}, {B} and {A}, any block at the bottom.", "Put {A}, {B} and {C} into one stack.",
    "Arrange {C}, {A} and {B} as a single stack.", "Collect {A}, {C} and {B} into one stack.",
]
unseen10 = [t for t in keep(sk["unseen"], ["A", "B", "C"]) if not re.search(r"\b(on|over|onto|atop|above)\s+\{", t)] + [
    "Stack {C}, {A} and {B} into one tower.", "Pile {A}, {B} and {C} on top of each other.",
    "Build a single stack from {B}, {C} and {A}.", "Stack {B}, {A} and {C} in any order.",
    "Put {C}, {B} and {A} into one stack.", "Make a tower out of {A}, {C} and {B}.",
]
write("stack_blocks_three_anyorder",
      "move the red, green and blue blocks to the center of the table and stack them into one tower, in any order",
      "{A} notifies the red block, {B} notifies the green block, {C} notifies the blue block", seen10, unseen10,
      pref=sk["preference"])
