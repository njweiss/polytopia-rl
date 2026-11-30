# Polytopia Headless Sim: Spec

This is the rulebook for the deterministic, headless Rust simulator of a reduced 1v1 Battle of
Polytopia and its RL training stack. The owner makes every rules decision; agents implement against
this document and its tests. Answered agent questions are logged one line each in `docs/DECISIONS.md`
and cited here as Q*n*; letter-number tags (C1, D5, J4, ...) cite clarifications in the milestone
briefs.

**Sources:** the owner's rulings and in-game values first, then the Polytopia wiki and the Tribes
framework, with [namu.moe](https://namu.moe/w/polytopia), the
[Pocket Gamer unit list](https://www.pocketgamer.com/the-battle-of-polytopia/the-battle-of-polytopia-cheats-and-tips-list-of-every-unit-and-tribe/)
and the [West Games damage calculator](https://west-games.com/polytopia-damage-calculator/) as
cross-checks for v2. Exact outcome parity with the real game is not required.

## Scope and rulesets

Both rulesets play a drylands (all-land) 1v1 map, Imperius against Imperius. `config.ruleset` selects
one: `v1` (default) or `v2`.

- **v1:** 11x11 map; 4 trainable units (Warrior, Rider, Archer, Defender) plus the Super Unit; skills
  Dash, Escape, Fortify, Static; 9 technologies; villages and city capture; border growth, city walls,
  workshops, parks; the Explorer; fog of war with optional full observability; veteran promotion.
- **v2:** v1 plus 7 technologies (Roads, Free Spirit, Trade, Chivalry, Mathematics, Construction,
  Smithery); 3 units (Swordsman, Catapult, Knight) and skills Stiff and Persist; roads and city
  connections; 4 economy buildings (Sawmill, Windmill, Forge, Market); Burn forest, Disband, Destroy;
  3 monuments (Park of Fortune, Gate of Power, Eye of God); corner lighthouses; a 6-channel
  damage-preview observation.

Rules marked **Under v2** apply only to `v2`. Under `v1`, every v1 rule, serialization, replay, and
hash is unchanged and v2 table entries are ignored.

**Config values:** turn cap (30), score weights, `max_city_level` (unset means no cap), `ruleset`, map
size (minimum 6), `full_observability`, `auto_recover` (off by default).

## Data tables

All rules data lives in JSON tables loaded through `sim_core::data::Tables`, never in code branches.

- **v1:** `data/units.json`, `techs.json`, `site_actions.json`, `rewards.json`, `rules.json`. Every
  entry appears exactly once, and reward menus cover every level from 2 up exactly once (Q3).
- **Under v2:** `data/v2/units.json`, `techs.json`, `site_actions.json`, `buildings.json`,
  `monuments.json`, `rules.json`, loaded on top of the v1 tables by
  `Tables::from_json_v2(units, techs, site_actions, buildings, monuments, rules)`. Every v2 entry
  appears exactly once, a prerequisite always has a lower tier, building adjacency names must name
  known buildings, and unknown fields in the three new formats are rejected (Q46).

### Units

| Unit | Cost (stars) | Health | Attack | Defense | Movement | Range | Skills | Unlocked by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Warrior | 2 | 10 | 2 | 2 | 1 | 1 | Dash, Fortify | available at start |
| Rider | 3 | 10 | 2 | 1 | 2 | 1 | Dash, Fortify, Escape | Riding |
| Archer | 3 | 10 | 2 | 1 | 1 | 2 | Dash, Fortify | Archery |
| Defender | 3 | 15 | 1 | 3 | 1 | 1 | Fortify | Strategy |
| Super Unit | reward only | 40 | 5 | 4 | 1 | 1 | Static | level 5+ reward |
| Swordsman (v2) | 5 | 15 | 3 | 3 | 1 | 1 | Dash, Fortify | Smithery |
| Catapult (v2) | 8 | 10 | 4 | 0 | 1 | 3 | Stiff | Mathematics |
| Knight (v2) | 8 | 10 | 3.5 | 1 | 3 | 1 | Dash, Fortify, Persist | Chivalry |

Unit `attack` is `f32` in the tables and in combat, so the Knight's 3.5 is exact (Q45).

**Skills**

- **Dash:** may attack after moving.
- **Escape:** may make one move after attacking, with a full movement budget.
- **Fortify:** receives the city and city-wall defense bonuses.
- **Static:** cannot be promoted to veteran.
- **Stiff (v2):** never retaliates.
- **Persist (v2):** each kill by the unit's own attack returns its phase to Moved, so with Dash it can
  attack again, with no limit. It does not restore movement beyond the kill-move onto the target's
  tile.

**Super Unit:** its only skill is Static. With no Dash, Escape, or Fortify it either moves or attacks
each turn and never gets a city or wall bonus. It cannot become a veteran and does not count toward
any city's unit capacity.

A Catapult has no Dash, so it cannot attack after moving. It attacks at Chebyshev distance up to 3
and, like every ranged unit, never kill-moves.

### Technologies

Cost is `4 + (city count × tier)`, where city count is the player's current number of cities.

| Tech | Tier | Requires | Unlocks |
| --- | --- | --- | --- |
| Climbing | 1 | none | Mountain movement and defense bonus; metal visible |
| Hunting | 1 | none | Harvest animal |
| Organization | 1 | none | Harvest fruit; crops visible (Imperius starts with it) |
| Riding | 1 | none | Rider |
| Archery | 2 | Hunting | Archer; forest defense bonus |
| Forestry | 2 | Hunting | Lumber hut; Clear forest |
| Farming | 2 | Organization | Farm |
| Strategy | 2 | Organization | Defender |
| Mining | 2 | Climbing | Mine |
| Roads (v2) | 2 | Riding | Road |
| Free Spirit (v2) | 2 | Riding | Disband |
| Trade (v2) | 3 | Roads | Market |
| Chivalry (v2) | 3 | Free Spirit | Knight; Destroy |
| Mathematics (v2) | 3 | Forestry | Catapult; Sawmill |
| Construction (v2) | 3 | Farming | Windmill; Burn forest |
| Smithery (v2) | 3 | Mining | Swordsman; Forge |

### Tile actions

Performed by the player as site actions on a tile (see Actions and legality).

| Action | Cost (stars) | Reward | Needs |
| --- | --- | --- | --- |
| Harvest animal | 2 | +1 population | Hunting |
| Harvest fruit | 2 | +1 population | Organization |
| Lumber hut | 3 | +1 population | Forestry, forest |
| Clear forest | 0 | +1 star | Forestry, forest |
| Farm | 5 | +2 population | Farming, crop |
| Mine | 5 | +2 population | Mining, metal |
| Burn forest (v2) | 3 | forest becomes field with crop | Construction, forest |
| Road (v2) | 3 | see Roads and city connections | Roads |

- Harvests consume the animal or fruit and need only the resource, so an animal under a lumber hut can
  still be hunted and the hut stays (Q2).
- Lumber hut, farm, and mine are improvements and consume nothing: the forest stays forest, a farm
  keeps its crop, a mine keeps its metal. A tile holds at most one improvement. Improvements change or
  disappear only through Destroy (v2) (Q2).
- Lumber hut, Clear forest, and Burn forest need a forest with no improvement. A lumber hut may stand
  on a forest with an animal, which stays; the forest still stops movement and still gives the Archery
  defense bonus (D3). Clear forest turns the tile into field with no resource and Burn forest into
  field with crop; either forfeits an animal on it.
- A friendly unit on the tile does not block a tile action; an enemy unit does (D10).

### Buildings (v2)

Economy buildings and monuments go on an **empty field tile**: field terrain with no resource,
improvement, building, monument, city, or lighthouse (P1, M3).

Economy buildings take their level from the improvements next to them (the 8 surrounding tiles), and
their output follows that level as it changes.

| Building | Tech | Cost | Placed on | Effect per level | Limit |
| --- | --- | --- | --- | --- | --- |
| Sawmill | Mathematics | 5 | field next to a lumber hut | +1 population per adjacent lumber hut | one per city |
| Windmill | Construction | 5 | field next to a farm | +1 population per adjacent farm | one per city |
| Forge | Smithery | 5 | field next to a mine | +2 population per adjacent mine | one per city |
| Market | Trade | 5 | field next to a sawmill, windmill or forge | +1 star per turn per level of the adjacent sawmills, windmills and forges | 8 stars; one per city |

When a neighbor is added, changes level, or goes away, the building's level and its population or
income change at once. Population goes to, or leaves, the city that owns the building's tile.

### Monuments (v2)

Each monument is free, gives its city +3 population and its owner 400 score, and is placed on an empty
field tile in the territory of one of the player's cities. A player may place each monument
once per game, after completing its task.

| Monument | Task (unlocks it) |
| --- | --- |
| Park of Fortune | one of the player's cities reaches level 5 (by growth or capture) |
| Gate of Power | the player has killed 10 enemy units |
| Eye of God | the player has discovered all four lighthouses |

Kills count as for veteran promotion (attack or retaliation, the Super Unit included). A monument is a
building: Destroy removes it with its population and score, and it cannot be placed again.

### Level-up rewards

The choice is forced and happens the moment population crosses the threshold. It can occur more than
once in a turn.

| New level | Choices |
| --- | --- |
| 2 | Workshop, or Explorer |
| 3 | City Wall, or Resources (+5 stars) |
| 4 | Population Growth (+3 population), or Border Growth |
| 5 and up | Park, or Super Unit |

- Going from level n to n+1 needs n+1 more population: cumulative 2, 5, 9, 14 for levels 2 to 5.
- Border Growth can be taken once per city. It claims unowned tiles within radius 2, never village or
  city tiles, and is legal even when it claims nothing (D7).
- Parks stack. There is no level cap.
- The level rises the moment the threshold is crossed, and the pending reward marks the open choice,
  so the menu depends only on the new level (D5).

## State definition

The sim holds full ground truth; each player's observation is a function of it. `apply(state, action)`
is a pure function of state and action, so the RNG (pcg32, C1) is part of the state. An illegal action
changes nothing (C12).

| Scope | Fields |
| --- | --- |
| Global | turn (round counter from 0, incremented when player 1 ends, Q1), current player, RNG state, config, winner |
| Player | stars, researched techs, explored mask (never shrinks); under v2 also kill count, lighthouses discovered, monuments unlocked and placed |
| Tile | terrain (field, forest, mountain), resource, improvement, owning city id (set at most once), occupying unit id; under v2 also road flag, building, lighthouse |
| City | owner, tile, level, population (signed), workshop flag, park count, wall flag, border-growth-used flag, pending reward, is-capital; under v2 also connected-to-capital |
| Unit | id, type, owner, position, health, max health, origin city (nullable), kills, veteran flag, promotion-available flag, phase, last direction |

Score is not stored; it is derived from state.

### Unit phases

| Phase | Meaning | Legal next actions |
| --- | --- | --- |
| Fresh | Nothing done this turn | Move, attack, capture, recover |
| Moved | A pre-attack move was used, or a Persist kill was made | Attack (only with Dash) |
| Attacked | An attack was made | One move (only with Escape) |
| Done | Turn spent | None (Promote and, under v2, Disband are still allowed) |

- Phase only advances within a turn and resets to Fresh at the start of the owner's turn.
- A melee unit that kills its target moves onto the vacated tile as part of the attack; that move does
  not use the Escape move. After a kill-move the phase is Attacked, so a Rider can still Escape (C11).
- Escape also applies after a move-then-attack.
- Newly trained units and a spawned Super Unit start Done (E6).
- Capture and Recover take a unit from Fresh straight to Done.

### Ownership

- Tile ownership is by city, not by player; a city's tiles follow it when it changes owner. A tile's
  owning city never changes once set.
- City capture transfers all the city's tiles, keeps its level, population and buildings, and orphans
  the previous owner's units from that city (origin becomes null; they never count toward capacity
  again).
- Village capture creates a level 1 city that claims the village tile and the unclaimed neighbors
  within radius 1. The new city's id is the number of existing cities, so ids are dense and never
  reused (F1).
- Unit capacity per city is `level + 1` living units whose origin is that city (D8). A unit that
  captures a village or city migrates its origin to that city. Super Units never count.

## Combat

Formulas are the wiki's. Arithmetic is `f32`, evaluated in exactly the order written, with half-up
rounding (Rust `f32::round` on non-negative values).

```latex
\begin{aligned}
\text{attackForce} &= \text{attacker.attack} \cdot \frac{\text{attacker.health}}{\text{attacker.maxHealth}} \\
\text{defenseForce} &= \text{defender.defense} \cdot \frac{\text{defender.health}}{\text{defender.maxHealth}} \cdot \text{defenseBonus} \\
\text{totalDamage} &= \text{attackForce} + \text{defenseForce} \\
\text{attackResult} &= \operatorname{round}\!\left(\frac{\text{attackForce}}{\text{totalDamage}} \cdot \text{attacker.attack} \cdot 4.5\right) \\
\text{defenseResult} &= \operatorname{round}\!\left(\frac{\text{defenseForce}}{\text{totalDamage}} \cdot \text{defender.defense} \cdot 4.5\right)
\end{aligned}
```

- `attackResult` is damage to the defender; `defenseResult` is retaliation damage to the attacker.
  Both forces use each unit's health before the attack.
- **Defense bonus:** 1 by default; 1.5 on forest (defender has Archery), on mountain (defender has
  Climbing), or in the defender's own city (defender has Fortify); 4 behind a city wall (also needs
  Fortify), replacing the city bonus rather than multiplying it (C8).
- **Retaliation** happens only if the defender survives, the attacker is within the defender's range,
  and the defender is not Stiff. An Archer attacking from two tiles away takes no retaliation from a
  melee unit.
- **Kill-move:** a melee (range 1) attacker that kills moves onto the target's tile unless the tile
  needs a tech its owner lacks (for example a mountain without Climbing). Ranged units never kill-move.
  An Archer may attack at distance 1 or 2 (C5).
- **Kills:** a kill by attack or by retaliation counts for the unit that made it, so both sides earn
  kills, and kills keep counting after promotion (C9).
- **Veterans:** after 3 kills a unit may promote. Promote is an explicit action, legal in any phase and
  not using the turn, that raises max health by 5 and fully heals. Static units cannot promote.

**Combat golden tests** (wiki calculator; HP before and after one attack)

| # | Attacker | Atk HP | Defender | Def HP | Defense bonus | Atk final HP | Def final HP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Warrior | 10 | Warrior | 10 | 1 | 5 | 5 |
| 2 | Warrior | 6 | Warrior | 10 | 1 | 0 | 7 |
| 3 | Warrior | 10 | Defender | 15 | 1 | 2 | 11 |
| 4 | Rider (veteran, max HP 15) | 15 | Defender | 11 | 1.5 | 7 | 8 |
| 5 | Defender | 15 | Archer | 10 | 4 | 11 | 9 |

All five match under `f32` with half-up rounding. Case 1 is an exact .5 tie (4.5 rounds to 5), which
rules out round-half-to-even. Case 2 is a retaliation kill. Case 4 needs the Rider's max health set to
15 (a veteran).

## Movement

Source: the wiki's Movement page.

- A unit reaches tiles within Chebyshev distance of its movement stat, subject to the rules below. Each
  step costs 1, cost rounds up, and fog tiles cannot be entered. Every step uses the explored mask from
  before the move (C2).
- **Rough terrain:** a unit may move onto a forest or mountain tile but no further that turn. Mountains
  also need Climbing.
- **Zone of Control:** a unit that arrives on a tile adjacent to an enemy unit cannot move further that
  turn; it can still attack with Dash. Only enemy units exert it, it applies on arrival and never to the
  start tile, and it ends when the enemy unit dies (C4). A unit that starts inside Zone of Control may
  leave it and re-enter it. An enemy on an unexplored tile still exerts it, so the movement mask can
  hint at a hidden unit (Q11).
- One unit per tile; units cannot enter or pass through occupied tiles, friendly or enemy. Unoccupied
  cities and villages can be entered, so a capture can follow next turn (C1).
- **Last direction:** one value per unit. A move (including a kill-move and an Escape move) sets it to
  the sign of the net displacement per axis; a ranged attack sets it toward the target. Recover,
  Promote and pushes leave it unchanged, and it is never reset between turns (C6).
- **Roads (v2):** a step between two tiles that both have a road, or a road and a city, costs 0.5 and
  ignores the forest stop; Zone of Control still applies. Costs round up, so a unit with 0.5 movement
  left can still enter a tile that costs 1 or more. The final tile needs no road, and an obstacle on the
  final tile does not block the move. Roads in neutral territory work for both players; roads in enemy
  territory work for neither.

### Forced unit spawn

When a Super Unit spawns on its city tile and a unit already stands there, the occupant is pushed.
Direction rules, in order:

1. A friendly unit that has ever moved is pushed the way it last moved.
2. An enemy unit that has ever moved is pushed opposite to its last move.
3. A ranged unit is pushed the way of its last move or last attack.
4. A unit with no last direction is pushed toward the map center, `(size - 1) / 2` on each axis with
   integer division (E9), using the sign of the offset per axis (so diagonally from a diagonal). On the
   exact center tile it is pushed south.
5. If the target tile is occupied or impassable (off the map, or a tile the pushed unit's owner cannot
   enter), probe the intended direction, then alternate counterclockwise and clockwise one neighbor at a
   time (45, 45, 90, 90, 135, 135, then 180 degrees). If no tile is free, the unit is removed from the
   game; this is not a kill.

- A pushed unit keeps its phase, reveals fog for its owner at its new tile, and may land on an empty
  city or village tile (E8).
- With one last direction per unit, a ranged unit that has one is caught by rule 1 or 2 (so an enemy
  Archer that only ever attacked is pushed opposite to its attack direction), and one without falls to
  rule 4. Rule 3 never fires (D11).

## Actions and legality

Every action has one actor. The sim exposes `legal_actions(state)` as structured values and
`apply(state, action)`; any encoding for the learner lives outside the sim.

| Actor | Action | Legal when | Effect |
| --- | --- | --- | --- |
| Unit | Move (tile) | Phase Fresh, or Attacked with Escape. Destination reachable under the movement rules. | Unit moves. Fresh → Moved; Attacked → Done. Explored mask updates. |
| Unit | Attack (tile) | Phase Fresh, or Moved with Dash. An enemy unit within range (Chebyshev) on an explored tile (C3). | Combat resolves. Phase becomes Attacked, or Moved after a Persist kill. |
| Unit | Capture | Phase Fresh. The unit stands on a village or enemy city. Any unit type (F4). | Village becomes a level 1 city, or the city changes owner. Phase Done. |
| Unit | Recover | Phase Fresh. Legal at full health. | Heals 4 in friendly territory, 2 elsewhere. Phase Done. |
| Unit | Promote | Promotion available, not already a veteran, not Static. Any phase. | Max health +5, full heal. Phase unchanged. |
| Unit | Disband (v2) | Free Spirit. Any phase. | Unit removed (not a kill); refunds half its cost rounded down (Super Unit counts as 10, refunds 5). |
| City | Train (unit type) | Player's city, empty city tile, unit unlocked, stars cover the cost, supported units below `level + 1`. | New unit on the city tile, phase Done. |
| City | Choose reward (option) | The city has a pending reward. | Applies the reward; may cascade into another level-up. |
| Site | Tile action | Tile owned by the player's city, no enemy unit on it, tech unlocked, tile meets the action's needs, stars cover the cost. | Population goes to the city that owns the tile; stars change per the tile action table. |
| Site | Build road (v2) | See Roads and city connections. | Road on the tile. |
| Site | Build building (v2) | Empty field tile owned by the player's city, no enemy unit, tech unlocked, adjacency and limit per the Buildings table, stars cover the cost. | Building placed at its current level. |
| Site | Build monument (v2) | Monument unlocked and not yet placed by the player. Empty field tile owned by the player's city, no enemy unit. | Monument placed: +3 population to the owning city, +400 score. |
| Site | Destroy (v2) | Chivalry. Tile owned by the player's city, no enemy unit, holding an improvement, economy building, or monument (roads cannot be destroyed). | Building removed without refund, with the population and score it gave; adjacent economy buildings lose levels. |
| Global | Research (tech) | Prerequisite researched, stars cover the cost. | Tech added. |
| Global | End turn | No reward pending. | Ends the player's turn. |

**Forced rewards.** If one of the player's cities has a pending reward, the only legal action is that
city's Choose reward; nothing else is legal, including Promote and End turn (D9). Several pending
cities resolve in ascending city id. A pending reward blocks only its owner, who chooses it at the
start of their turn; a captured city keeps its pending reward and the capturer must choose it at once
(Q49).

**Capture:** a capture must be the unit's first and only action of the turn, so a unit enters the tile
one turn and captures the next, and has to survive in between. A defender on the tile must be killed
first.

## Turn flow, economy, and termination

### Start of a player's turn

1. Add income to the player's stars.
2. Reset every unit of that player to phase Fresh (last direction is kept).
3. The player acts until End turn.

Player 0 always moves first. Neither player gets income on their first turn (turn 0), only the
starting stars (D1, C10).

### Income

- Each city gives 1 star per turn per level; the capital gives 1 more.
- Each workshop and each park gives 1 star per turn.
- **Under v2,** each Market gives its income (see Buildings).

### Population and levels

- Population is stored per city and credited to the city that owns the tile acted on. Starting
  population is 0 for a capital and for a captured village.
- Cumulative population for level L is `L(L+1)/2 - 1` (2, 5, 9, 14 for levels 2 to 5). Crossing a
  threshold sets a pending reward at once; a reward such as +3 population can trigger another level-up.
- **Under v2,** population also comes from city connections, economy buildings, lighthouses, and
  monuments, and can be lost: when a building that gave it is destroyed or loses levels, and when a
  city connection is lost. A city's level never goes down; its population may fall below the current
  threshold, even below zero, and must grow back past it before the next level-up.

### Roads and city connections (v2)

- **Placement:** a tile with no road, city, mountain, or lighthouse (M3). A road keeps the tile's
  terrain and may share the tile with an improvement, building, or monument. In the player's own
  territory the usual site-action rules apply (no
  enemy unit on the tile); in neutral territory the tile must be explored and unoccupied, including
  under a neutral village; never in enemy territory. Building a road is the `BuildRoad` site action.
- **Lifetime:** roads cannot be destroyed. A road under a neutral village disappears when the village
  is captured.
- **City tiles count as roads** for their owner, both for movement and as links in a connection
  path, so a road is never built on a city (R2).
- **Connection:** a city is connected when roads link it to its owner's capital; the path may pass
  through the owner's cities. On becoming connected, the city and the capital each gain +1 population;
  on losing the connection, both lose it. Connections are recomputed after every non-terminal action,
  in ascending city id with losses before gains (R3, Q50), and not after the action that ends the game
  (Q48). A road (even a neutral one the other player builds) can connect a city and level it up during
  the other player's turn; the reward waits for its owner (see Forced rewards).

### Lighthouses (v2)

- A lighthouse stands on each of the four corner tiles. Lighthouse tiles are always field with no
  resource, village or city, and units may occupy them.
- They start fogged for both players, even inside the capital's starting vision.
- The first time a player removes the fog over a lighthouse, by a unit's vision or the Explorer, that
  player's capital gains +1 population, once per lighthouse per player.

### Explorer

- Granted by choosing Explorer at level 2 and resolved entirely inside that Choose reward action. It is
  not a unit, takes no tile, and never appears in the state.
- It spawns on the granting city's tile, makes 15 moves, then disappears. It sees radius 1 around each
  tile it reaches (no mountain bonus), ignores units and Zone of Control, and is blocked only by
  mountains when the owner lacks Climbing. Its random draws come from the state's RNG.

**Walk.** Each of the 15 moves repeats these steps (the wiki's algorithm):

1. Scan for fog (tiles the owner has not explored) that the explorer could uncover by standing on a
   tile within 4 steps; with radius-1 vision, fog up to 5 tiles away counts.
2. Candidates are tiles within 4 steps from which standing there uncovers at least one fog tile. The
   nearest candidates win.
3. Among equally near candidates, score each by the number of fog tiles it uncovers, capped at 4, minus
   0.5 if the explorer already crossed that tile in this walk.
   - 3b. **Under v2,** a candidate whose uncovered fog includes a lighthouse gets +3.5, added after the
     cap, so one fog tile hiding a lighthouse (4.5) beats every candidate without one.
4. If the best score is still tied, pick one at random, with candidates in row-major order.
5. Move one step toward the winner. If several first steps lie on shortest paths, pick one at random,
   in row-major order.
6. If no fog is within reach, step to a random adjacent passable tile, preferring tiles not yet visited
   and falling back to any passable neighbor (E3).

- The visited set includes the start tile, and the explorer reveals radius 1 at its start (E1).
- Random draws happen only on a tie, in the order given (E2). All 15 moves are always taken (E5).
- Candidates exclude the current tile. Distance is BFS over passable tiles; forests, fog and occupied
  tiles do not block (E4).
- Every visited tile is already revealed, so it is never a candidate and the 0.5 penalty never changes
  a choice; the rule stays as written (Q4).

### Starting state

- One capital, one Warrior on the capital tile, 5 stars, the Organization tech. One coin flip per game
  assigns the two capitals to the players (C10).
- Visible tiles: everything within Chebyshev distance 2 of the capital (except lighthouses under v2).
- The capital's initial border radius is 1. Units see Chebyshev radius 1, or 2 on a mountain. Cities
  see every tile they own.

### Termination

- Capturing the other player's capital wins; the game ends at once (F3).
- Otherwise the game ends when player 1 ends turn N - 1, so each player gets N turns (N = turn cap,
  ≥ 1, set to 30), with no income or unit reset after that (F5). The higher score wins; only exactly
  equal scores draw. A player with no units and no stars can still end turns (F9).
- Reaching the cap is a true termination, not a truncation: the learner must not bootstrap through it.

### Score

Source: the wiki's Score page, reduced to these rules. Score is a `u32` computed on demand (F6);
weights live in config. Both players' scores are public.

| Term | Points |
| --- | --- |
| Units alive | 5 per star of cost: Warrior 10, Rider/Archer/Defender 15, Swordsman 25, Catapult/Knight 40; Super Unit 50 |
| Territory | 20 per tile owned by the player's cities |
| Exploration | 5 per tile in the player's explored mask |
| Cities | 100 per city, plus 50 per level above 1, plus 5 per surplus population |
| Parks | 250 each |
| Technology | 100 × tier per researched tech, including the starting tech |
| Monuments (v2) | 400 each |

- **City points** are `100 + 50 × (level - 1) + 5 × surplus`, where surplus is population beyond the
  current level's threshold (F7). (The wiki scores 5 per population and a level-up bonus of
  `50 - 5 × level`, so each level is worth 50 in total.) Under v2, surplus is floored at 0.
- Roads and economy buildings score only through the population they give.
- **Starting score is 515** per player: capital 100, territory 9 tiles = 180, exploration 25 tiles =
  125, Warrior 10, Organization 100.
- A captured city moves its city, tile, and park points to the new owner. Orphaned units keep scoring
  for their owner.
- Under full observability, exploration is 605 for both players on an 11x11 map (F8).

## Map generation

Map generation follows the Tribes framework's `LevelGenerator` on a drylands map, with water and ruins
skipped and the wiki's domain system unused. Where Tribes and the wiki disagree, Tribes wins.

### Pipeline

All randomness comes from the game's RNG (Java's `Random` is not replicated, so maps do not match
Tribes seed for seed). Capitals use rows and columns 2 to size - 3; the minimum size is 6, the first
with two distinct capitals (Q16).

1. Every tile starts as field.
2. **Capital 1:** uniform over the tiles with row and column both in 2 to size - 3 (49 tiles on 11x11).
3. **Capital 2:** among those tiles, uniform over the ones with the largest Chebyshev distance to the
   nearest existing capital.
4. **Forest and mountain:** for each non-capital tile in row-major order, draw `u` in [0, 1): forest if
   `u` < forest probability, mountain if `u` > 1 - mountain probability, else field.
5. **Village map:** mountain and map-edge tiles never hold a village. Each capital is a city; its ring 1
   (8 tiles) is marked inner and ring 2 (16 tiles) outer. A tile in two sites' rings keeps the stronger
   inner mark; marks never downgrade (C5).
6. **Villages:** repeatedly take the first unmarked eligible tile in row-major order, make it a village,
   and mark its rings as above, until none is left. A village on a forest replaces the forest. Capital
   and village tiles are field with no resource (C2).
7. **Resources** (row-major; none on village or city tiles; only on tiles marked inner or outer, with
   outer at one third of the probability):
   - Field: fruit with probability `f × (1 - c / 2)`; failing that, crop with `c × (1 - f / 2)`.
   - Forest: animal. Mountain: metal.
8. **Imperius guarantee:** while a capital's ring 1 holds fewer than 2 fruit, overwrite a uniformly
   chosen ring-1 tile with field plus fruit.
9. **Under v2,** the four corner tiles become fogged field lighthouses with no resource.

There are no validity checks beyond the pipeline: all-land maps need no connectivity check, and
Climbing is open to both players.

### Parameters

From the Tribes `terrainProbs.json`. Its Imperius multipliers are all 1, so each probability is its
base value; the wiki's Imperius multipliers (2.0x fruit, 0.5x animals) are not applied.

| Parameter | Value |
| --- | --- |
| Forest probability | 0.40 |
| Mountain probability | 0.15 |
| Fruit `f`, crop `c` | 0.5 each |
| Animal, metal | 0.5 each |
| Outer-ring factor | one third |

**Resulting rates** (percent of tiles of that terrain)

| Terrain | Outcome | Inner (ring 1) | Outer (ring 2) |
| --- | --- | --- | --- |
| Field | Fruit | 37.5 | 12.5 |
| Field | Crop | 23.4 | 10.9 |
| Field | Empty | 39.1 | 76.6 |
| Forest | Animal | 50.0 | 16.7 |
| Forest | Empty | 50.0 | 83.3 |
| Mountain | Metal | 50.0 | 16.7 |
| Mountain | Empty | 50.0 | 83.3 |

### Measured behavior

From 20,000 seeds of this pipeline; the statistical tests check these within tolerance.

- **Terrain shares:** 36.1% forest, 14.5% mountain, 49.4% field (wiki: 38, 14, 48). They fall below the
  raw probabilities because villages replace forests and the Imperius guarantee overwrites ring tiles
  (C4).
- **Imperius guarantee:** expected ring-1 fruit is 1.35, so about 60% of capitals need an overwrite.
- **Capital separation:** 3 tiles about 2% of the time, 4 about 16%, 5 about 33%, 6 about 49%. Capital
  2 averages 3.0 tiles from the center, capital 1 2.3.
- **Villages:** about 6.7 per map (4 to 7). Counting each for its nearer capital, the two counts differ
  by 2 or more in about 60% of maps, and the layout leans toward the top-left from the row-major scan.
- **Fairness:** the generator is asymmetric, so each game assigns players to capitals at random and
  evaluation plays each seed twice with seats swapped. Mirrored maps are not used: under fog they leak
  the opponent's layout.

## Observation, action space, and training

### Observation

`observe(state, player)` reads only `PlayerView`. Explored tiles show live state; the only hidden
information is unexplored tiles and the opponent's private state (stars, techs, income, unit phases).
The observation is fixed-size `float32`: a channels-first board `(C, H, W)` plus a global vector
`(G,)`, pinned by `obs_hash` (J2, J9). The v2 layout keeps the v1 layout as an exact prefix.

- **Board channels** (v1: 37; v2: 64):
  - 0–36: `explored`, terrain (3), resource (4), improvement (3), `village`, territory (mine/enemy),
    city (mine/enemy, normalized level, capital), own unit type (5), enemy unit type (5), health
    fraction, own unit phase (4), `veteran`, `can_promote`, `can_harvest`, `can_build`.
  - 37–63 (v2): own/enemy v2 unit types (3 + 3), `road`, `city.connected`, economy buildings (4),
    normalized `building.level`, `lighthouse`, monuments (3), legality flags (`can_build_road`,
    `can_build_building`, `can_build_monument`, `can_destroy`), and 6 damage-preview channels.
- **Global features** (v1: 18; v2: 33):
  - 0–17: normalized stars, income, turn fraction (`turn / turn_cap`), pending-reward flag, own score,
    opponent score, score difference, city count, unit count, 9 v1 tech flags.
  - 18–32 (v2): 7 v2 tech flags, `min(kills, 10) / 10`, lighthouses discovered / 4, 3
    monument-unlocked flags, 3 monument-placed flags.
- Crops need Organization and metal needs Climbing, so the observation depends on the explored mask
  and the player's techs. Unexplored tiles are all zeros apart from `explored`. Enemy units show
  health and veteran status, not phase (J2). A terminal observation is valid, from the observer's
  side, with every mask false (J3). Unbounded values are normalized and clipped.
- `full_observability` sets the explored mask to all ones. Otherwise the mask grows when a unit moves
  and whenever a city is founded, captured, or gains tiles.
- **Damage preview (v2):** `PlayerView::attack_preview(unit, target)` evaluates the combat formula with
  the defender's true defense bonus (`dealt`, `retaliation`, `defender_dies`, `defense_bonus`) for every
  legal attack. This is a deliberate exception to hidden techs. The observation aggregates it over
  legal attacks:
  - Per target tile: `preview.target_can_kill` (binary), `preview.target_max_dmg`
    (`max(dealt / target.hp)`), `preview.target_min_retal` (`min(retaliation / attacker.hp)`),
    `preview.target_def_bonus` (`defense_bonus / 4.0`).
  - Per attacker tile: `preview.attacker_can_kill` (binary), `preview.attacker_max_dmg`
    (`max(dealt / target.hp)`).

### Action space

One environment step is one game action; End turn is a global action. The learner picks in three
conditional stages:

1. **Actor:** logits over `3 × size × size + 1` slots, three per tile (unit, city, site) plus one
   global slot. A unit and a city never share a slot (J6).
2. **Action type:** conditioned on the actor and masked to legal types. v1 has 10 types; v2 appends
   `Disband`, `BuildRoad`, `BuildBuilding`, `BuildMonument`, `Destroy` (15).
3. **Argument:** per-tile logits for `Move` and `Attack`; small enum heads for `Train`, `ChooseReward`,
   `Site`, `Research`, and (v2) `BuildBuilding` and `BuildMonument`. `Capture`, `Recover`, `Promote`,
   `EndTurn`, `Disband`, `BuildRoad`, and `Destroy` take no argument (J7).

Masks at each stage come from `legal_actions`. The joint log-probability sums only the heads that
fired, and entropy is the sum of conditional entropies along the sampled path.

### Environment and reward

- The Rust sim is exposed through PyO3 (`sim-env`, `sim-py`) and vectorized in Python (`SyncVecEnv`).
  `Env` runs in bot mode (opponent turns execute inside `step`) or two-seat mode (the caller supplies
  every action), under either ruleset.
- **Reward:** `terminal_weight × (+1 win, -1 loss, 0 draw) + shaping_weight × (gamma × phi' - phi)`,
  with `phi = (my score - opponent score) / 1000` and terminal potential 0. In bot mode a step's reward
  spans the opponent's turn (J4). The Rust `Env` defaults to `shaping_weight = 0`; training configs use
  1.0 (K3), optionally annealed linearly in self-play (`shaping_anneal_steps`, `shaping_end`).
  Self-play recomputes the same formula in Python, checked against Rust (L11).
- Every episode seed is replayable. The learner's seat is the seed's parity, so a seed range is
  side-swapped (J10). Episodes truncate after 5,000 agent actions, separately from the turn cap (J5).
- Seed ranges never overlap: training below `1e9`, evaluation and the suite in `[1e9, 1.5e9)`, ratings
  and tournaments from `2e9` (K6).

### Policy and training

- **Network (`PolicyNet`):** `arch="v1"` is a Conv/ResNet trunk with a shared attention key for the
  argument heads. `arch="v2"` adds CoordConv, pre-norm `GroupNorm` + SiLU residual blocks with FiLM
  from pooled context and globals, and separate `move`/`attack` keys with QK `LayerNorm` and a 2D
  relative position bias.
- **Algorithm:** hand-written CleanRL-style PPO with conditional actor, type, and argument masks (K1),
  `gamma = 0.999` (K4), conditional-path entropy (K8), and linear LR annealing to zero by default.
- **Curriculum:** scripted-bot stages (`random` → `economy` → `economy` + `rush`), advanced on training
  win rate (K7).
- **v1→v2 transfer:** prefix warm-start (`warm_start_checkpoint`: copy the shared v1 channel, global,
  and head prefixes into a v2-observation network, new inputs zero-initialized) or factored KL
  distillation from a v1 teacher over the three action stages (`teacher_checkpoint`, `distill_coef`,
  `distill_steps`, `distill_temp`), with the coefficient decaying linearly and one teacher pass per
  rollout.
- **Self-play, legacy:** a snapshot pool (cap 40, `p_latest` 0.5, `p_bot` 0.4) with
  `rollout="interleaved"` or `"lockstep"` and `opponent_forward="per_snapshot"` or `"stacked"`. Pool
  thinning and the snapshot draw follow Q25.
- **Self-play, revised:** barrier-free streaming rollouts (`rollout="stream"`, GAE over segments via
  `compute_gae_segments`), `opponent_forward="auto"`, live two-sided self-play (`p_self`), PFSP
  (`"hard"` or `"variance"`) over the pool and the `selfplay_bots` entries, pinned cross-arch
  `anchor_checkpoints`, win-rate-gated snapshots, shaping annealing, and paired seeds.
- **v2 training path:** the v2 bot curriculum (`v2_curriculum.json`, `arch="v2"`) distilling from a v1
  curriculum checkpoint, then revised self-play (`v2_selfplay_revised.json`) from its final weights.
  Evidence: `docs/RL_REPORT.md`, Milestones 22 and 23.

### Evaluation and versioning

- **Suite:** 8 fixed conditions (`random_e0`, `economy_e0`, `rush_e0`, `economy_e20`, `rush_e20`,
  `economy_fullobs`, `rush_fullobs`, `rush_e0_sampled`), 200 side-swapped seeds, greedy unless the
  condition says sampled. Adding a condition is a spec change (L6). Full observability is a diagnostic
  of distribution shift, not a target (L7). Reports always show win rate by seat (L10).
- **Ratings:** Bradley-Terry fits in Elo units from side-swapped matches, `random` anchored at 0,
  draw = 0.5, one virtual 0.5-0.5 game per played pair (L5).
- **Spec hashes:** checkpoints store `obs_hash` (loading refuses on mismatch) and `rules_hash` (warns
  on mismatch; covers `data/`, `data/v2/`, the ruleset, and `RULES_VERSION`, which is bumped by hand
  when rules change in code) (L9, Q22). For `size = 11`:
  - v1: `obs_hash = d5f9b1033cfd55ca`, `rules_hash = a8b52b91eae34503`
  - v2: `obs_hash = c15247decc21ae4f`, `rules_hash = ed271736a688e86d`
- `ruleset` is omitted from serialized v1 config JSON, so v1 replays and hashes are byte-identical to
  before v2 existed.

## Bots

Random, Rush, and Economy. They see a fog-restricted `PlayerView`, never the full state, and are
stateless functions of the view and their own RNG stream (H1). They judge fights with defense bonus
1.0, since enemy techs are hidden (H2). When no reachable tile gains vision, a unit heads for the
nearest explored tile that does (Q10). The bot rules in `docs/MILESTONE_8.md` are the v1 bots' spec,
so changing them is a spec change (H6).

- **Rush** takes the Explorer at level 2 and the Super Unit at level 5; **Economy** takes neither (H5).
- **Under v2,** Rush researches Riding → Free Spirit → Chivalry, trains Knight → Rider → Warrior by
  priority, and builds unlocked monuments. Economy researches every tech, builds monuments and economy
  buildings (Market, Forge, Sawmill, Windmill), and trains Swordsman → Catapult → Warrior while it has
  fewer than 2 units per city.
- **Gate:** Rush and Economy each beat Random in at least 80% of side-swapped games; a draw is not a
  win (H3). Rush beats Economy 84% of the time, outside the 25–75% target; accepted (Q13).

## Tooling

- A text renderer for the board and an HTML replay viewer, both ruleset-aware; the `polytopia` CLI
  takes `--ruleset`.
- Replay logs (version 1) store the seed, the actions, and a state digest per step. The digest covers
  all state except the constant tables and identifies a state for verification; it is not a security
  hash (G1, G2). Under v2 it appends the ruleset byte, road flags, city connections, economy buildings,
  lighthouses, monument state, and kill counts, and hashes all 16 tech bits (Q42, Q47).

## Invariants and tests

Agent-written code is accepted only when these pass.

**Determinism**

- The same seed and action list always produce the same state, bit for bit.
- Every game can be written as a replay log and replayed to identical states.
- The RNG state is part of the game state, so cloning a state clones its future.

**Invariants checked after every action in randomized playouts**

- A tile's owning city, once set, never changes.
- Every unit and city sits on exactly one tile, and no tile holds two units.
- A unit's phase only advances within a turn, and all phases reset at the owner's turn start.
- The explored mask never shrinks.
- Health stays between 0 and max health, and dead units are removed.
- Stars never go negative.
- Supported units per city never exceed `level + 1`, except through the capture rules.
- Observations contain no information from unexplored tiles, and no crop or metal data without the
  matching tech.

**Mask correctness (property tests)**

- Every legal path through the factored heads is a legal action in the sim, and every legal action is
  reachable through the heads.
- With a pending reward, only that city's Choose reward is legal.
- Random legal playouts over thousands of seeds finish without panics or illegal states.

**Golden tests**

- Combat: the five calculator cases above, plus a unit test of the rounding function on .5 inputs.
- Movement: reachable-tile sets for scripted boards, including Zone of Control, forest, mountain, Rider
  double moves, and roads.
- Forced spawn: one scripted case per direction rule and the probe fallback.
- Level-up cascades: a +3 population reward that triggers a second level.
- Capture: village to city, and city transfer with tiles, level, and buildings kept.
- Score: the 515 starting score, and a scripted game where each term changes by exactly its weight.

**Map generation**

- Reproducible from the seed, bit for bit.
- Capitals are 2 or more from the edge, and each later capital is at maximum distance from the earlier
  ones.
- Villages are at least 3 from any city or village, never on the map edge or a mountain, and no
  eligible tile remains unmarked; the tests replay the greedy placement in full (C3).
- Resources appear only within 2 tiles of a city or village, and the Imperius guarantee holds on every
  map.
- Over many seeds, capital separation, village counts, and terrain shares match Measured behavior
  within tolerance.
