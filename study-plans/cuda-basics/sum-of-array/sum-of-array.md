# Sum of Array

A **sum reduction** combines all the values of an array into one total. For an energy meter that records the change in stored energy during each interval of a day, gains are positive and withdrawals are negative. The total gives the net change. The parallel challenge is to let many threads contribute while counting every interval exactly once.

## What a partial sum represents

Let $x_i$ be the reading at position $i$ of the input vector, which contains $N$ float32 values. The result is a single number $S$ representing the entire interval covered by the vector.

$$
S = \sum_{i=0}^{N-1} x_i
$$

A partial sum makes the same promise for a smaller collection of positions. A morning total covers the morning readings, and an afternoon total covers the afternoon readings. Combining them gives the total for both periods if there is no overlap or gap.

The value of a partial sum alone tells you little about its coverage. A total of zero could come from an empty period, a quiet period or a busy period whose gains and withdrawals balanced exactly. Keeping track of which positions a total represents is often more informative than following the number alone.

Consider seven changes in order, given by $(6,-2,5,-8,3,4,-1)$. Their running totals are six, four, nine, one, four, eight and seven. The final change is seven units, although the meter recorded much more activity along the way.

A running total gives an answer for every prefix of the input. This exercise only needs the final total. That freedom allows groups of readings to be added independently before any one group knows what happened earlier in the day.

## A balanced tree of additions

Pair the seven readings in their original order, leaving the last one alone. The first pair gives four, the next gives negative three, the third gives seven and the unpaired reading remains negative one.

| Positions covered | Readings | Partial sum |
| --- | --- | --- |
| $0,1$ | $6,-2$ | $4$ |
| $2,3$ | $5,-8$ | $-3$ |
| $4,5$ | $3,4$ | $7$ |
| $6$ | $-1$ | $-1$ |

The first two partial sums combine to give one, covering positions zero through three. The remaining two combine to give six, covering positions four through six. Adding one and six yields seven, the same answer as the running total.

Draw a line from each number to the subtotal that consumes it. The resulting diagram is a **reduction tree**. The original readings form the leaves, and the final total sits at the root. Each internal point represents the merging of two disjoint groups.

A useful observation is that the first three additions have no dependence on each other. They can happen at the same time. The two additions in the next round can also happen together once their inputs are ready. The final addition depends on both of those results.

The unpaired reading deserves attention. It survives the first round without changing and participates in the next. Discarding it would give eight, while counting it twice would give six. A group can be smaller than its neighbors and still have equal claim to the final total.

## Counting work and waiting separately

Both the running total and the tree above use six additions when the first reading starts the running total. Each addition replaces two quantities with one, so combining seven readings into one quantity requires six such merges.

What changes is the longest chain of dependent additions. A running total needs its previous answer before accepting the next reading. A balanced tree can roughly halve the number of remaining quantities in each round.

| Readings | Pairwise additions | Balanced rounds |
| --- | --- | --- |
| $8$ | $7$ | $3$ |
| $16$ | $15$ | $4$ |
| $256$ | $255$ | $8$ |
| $1024$ | $1023$ | $10$ |

Doubling the input adds one round to a balanced tree for these powers of two. The amount of arithmetic still grows with the number of values. The shorter chain describes how much work could overlap if enough workers and communication resources were available.

Real GPU execution also spends time fetching readings, making intermediate sums visible and waiting for dependent work. A tree with eight mathematical rounds does not imply that a block finishes in eight clock cycles. It tells us where opportunities for parallel execution come from.

## Zero has two different roles

An **identity** is a value that leaves another value unchanged when combined with it. Zero is the identity for addition because $a+0=a$ for every ordinary finite number $a$.

That property lets an empty group participate in an addition without altering the result. The seven readings could be viewed as eight leaves with an extra zero at the end. The last pair would produce negative one, exactly the value carried forward earlier.

A real zero in the input has the same arithmetic effect but a different meaning for coverage. It occupies an actual position. Replacing a real reading with zero because its position happens to be inconvenient silently removes its contribution.

There is also a distinction between an empty group and a running total that has already collected work. The supplied result buffer starts at zero before the calculation begins. Once a contribution has arrived, resetting the total to zero would erase that contribution.

These observations give three ways to interpret a zero during a sum.

- A zero from the data represents a real reading with no net change.
- A zero representing an empty group keeps a mathematical combination well defined.
- A zero used to start a fresh accumulation describes the state before any group has contributed.

The same numerical value can serve all three purposes. The timing and the set of positions it represents determine whether it belongs in the calculation.

## From a block to the whole vector

The supplied launch groups 256 threads into a block. For a vector of 600 readings, the grid contains three blocks. Their consecutive regions contain 256, 256 and 88 readings respectively.

A vector filled with ones makes the coverage visible. Each partial sum equals the number of readings it covers, so the expected total is 600. A result of 512 suggests that the final group had no effect. A result of 768 would correspond to counting every available thread position as a real one.

The last block still contains 256 threads. A position beyond the end has no valid input to read, even when the mathematical contribution assigned to that empty position is zero. The difference between a valid memory access and an identity value matters especially at the end of the allocation.

Now put negative one at every valid position in the final region and keep the first two regions positive. The expected total becomes $256+256-88=424$. This change distinguishes counting positions from actually adding the signed values that occupy them.

A block can arrange cooperation among its own threads. The total for the whole vector also depends on blocks that can execute at different times. A completed local sum represents progress toward that total, with no guarantee about how much progress the other blocks have made.

## When a subtotal becomes safe to read

Consider four readings $(8,3,-2,6)$. The intended first round produces eleven and four, and the second round combines them to give fifteen. A worker responsible for the final addition needs both first-round results.

If the location intended for four still contains the earlier reading of negative two, combining eleven with that stale value gives nine. Every original reading may have been fetched correctly. The error comes from reading a location before it represents the intended group.

Shared memory provides storage that threads in the same block can use to exchange values. A block barrier establishes a point at which participating threads have reached an agreed stage and their preceding writes are visible to the group. That agreement matters whenever one thread consumes another's intermediate result.

As a tree narrows, fewer threads have arithmetic to perform. A thread that has finished its own addition may still be part of a collective synchronization point. Whether it owns another addition and whether others depend on its participation are separate questions.

The same reasoning applies when a location is reused. An earlier subtotal must remain available until its consumers have finished reading it. Replacing it too soon can be as harmful as reading a new subtotal too early.

## Several groups sharing a single destination

The result buffer has space for one float. Writing each block's total into that same slot independently would leave whichever value was written last. Even updating the slot by reading its value and adding a subtotal can lose information when two groups overlap.

Consider a current total of forty and two arriving contributions of seven and negative three. If both groups observe forty, they propose forty-seven and thirty-seven respectively. Neither replacement includes both contributions, although the correct total is forty-four.

An indivisible update, often called an atomic update, makes each change to a shared quantity take effect as a whole relative to competing updates. The second change then acts on the total left by the first. In this example either order gives forty-four.

A barrier inside one block cannot provide that agreement across the grid. The other block may start much later, finish earlier or run concurrently. The shared destination must remain correct under all of those possibilities.

There is a performance consequence to sharing one location. Changes to that location are ordered relative to one another, so a large number of small contributions can compete for access. Combining more readings locally reduces that competition while increasing the amount of local cooperation.

## Rounding gives grouping a visible effect

A float32 number has a limited number of significant binary digits. As magnitudes grow, the gap between neighboring representable values grows too. At $2^{24}=16777216$, the next larger float32 value is two units away.

Take the four readings $(16777216,1,1,-16777216)$. Their exact total is two. Under the usual round-to-nearest rule with ties going to the even significand, adding one to the first value rounds back to the original value.

A running total that encounters the two ones separately can lose each of them and finish at zero. Combining the two ones first gives two, which can be added exactly to the large positive value. The final subtraction then yields two.

This example explains why a reduction can include every reading and still produce a different rounded answer from another ordering. A balanced tree generally shortens the number of rounding steps along each contribution's path. The particular magnitudes and signs still influence the final error.

For the earlier vector of 600 ones, every positive integer subtotal up to 600 fits exactly in float32. A large discrepancy there points away from ordinary rounding. Simple exact totals are valuable when reasoning about which group went missing.

## A few changes that reveal the coverage

Start with a vector of 513 zeros. Place two at the first position, four at position 255, eight at position 256 and sixteen at position 512. The expected total is thirty.

The four contributions are powers of two, so each has a distinct effect on the answer. A total of fourteen leaves out the final sixteen. A total of twenty-two leaves out the eight at the beginning of the second region. A total of twenty-six leaves out the four at the end of the first region.

Those interpretations assume that the only error is an omission. A duplicate or another incorrect value can mimic a missing term. Moving one marker at a time helps distinguish a particular position from an entire region that never contributes.

The vector also illustrates why adding trailing zeros is a useful experiment. Extending the length past another block boundary changes the number of participating groups while preserving the mathematical total. Any new contribution should be exactly zero.

## A single reading still defines a sum

At length one, the sole reading already represents the whole vector. A value of negative seven must remain negative seven, even though the block has many more positions than valid readings. No additional real reading exists to balance it.

At the other extreme, ten million readings require many blocks under the supplied launch. The output still represents a single collection of positions. The same coverage rule explains both sizes, with every original reading represented once and every empty region leaving the total unchanged.

## Common mistakes to avoid

- **Dropping an unpaired reading.** An odd group still belongs to the next subtotal even when it has no partner yet.
- **Confusing spare positions with input values.** Empty positions contribute the identity without granting access beyond the buffer.
- **Reading an unfinished subtotal.** A shared location can still represent an earlier round when another worker needs its new value.
- **Restarting an active accumulation.** Clearing a total after contributions arrive erases the work already represented there.
- **Assuming one block finishes last.** Block numbering describes regions of work and gives no reliable completion order.