"""Write description/task_instruction/<variant>.json for the six bimodal variants.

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
