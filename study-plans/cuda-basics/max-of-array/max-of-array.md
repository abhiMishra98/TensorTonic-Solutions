# Max of Array

A classifier can assign a score to every possible label, and even its highest score may be negative. Finding the maximum gives the strongest score available in the array. On a GPU, the challenge is to let many groups examine different scores while ensuring that the largest genuine reading survives every comparison.

## A maximum is an observed value

Let $x_i$ be the score at position $i$ in a vector of $N$ float32 readings, with positions counted from zero. The maximum $m$ is the largest of those readings.

$$
m=\max_{0\leq i<N} x_i
$$

Two conditions describe a maximum for a nonempty array of ordinary finite values. Every reading is less than or equal to $m$, and at least one reading equals $m$. The second condition rules out answers that are merely convenient upper bounds.

Take the scores $(-8,-2.5,-6,-4)$. Zero is greater than every score, but no label received zero. The highest observed score is negative two and a half, which satisfies both conditions.

The distinction also matters when a score occurs several times. Adding another copy of negative two and a half leaves the maximum unchanged. A task asking which label earned that score would need a rule for choosing among the labels. This exercise asks for the score itself, so both occurrences represent the same answer.

A useful way to read a negative score is to place it on a number line. The maximum is the farthest point to the right. The negative eight has the greatest absolute magnitude in this example and lies farthest to the left.

## The strongest score in each group is enough

Consider a longer list of scores from three groups of labels. The first group contains three values, the second contains two and the last contains four.

| Group | Scores | Highest score |
| --- | --- | --- |
| First | $-7,-1.5,-4$ | $-1.5$ |
| Second | $-3,-2$ | $-2$ |
| Third | $-9,-5,-0.75,-6$ | $-0.75$ |

The first group can pass along negative one and a half. Any score capable of beating that value also beats the two smaller scores in the same group. The group therefore loses no information relevant to the maximum by keeping just its highest score.

Comparing the first two group results leaves negative one and a half. Comparing that result with negative three quarters gives negative three quarters as the full maximum. Only the three group representatives need to meet, even though the original array contains nine scores.

The argument holds for any group size. Every discarded value has a surviving representative at least as large as itself. If that representative later loses a comparison, the new survivor is at least as large again.

Following this chain from any original reading leads to a final value greater than or equal to that reading. Since the survivor came from the original array, both conditions for a maximum hold. This is a useful proof of why a parallel reduction can safely discard so much data.

## Grouping changes the work without changing the winner

A reduction combines several values into one summary. For a maximum, the summary is a candidate that has survived comparisons against all other readings represented by its group.

For three finite scores $a,b,c$, either grouping gives the same largest value.

$$
\max(\max(a,b),c)=\max(a,\max(b,c))
$$

This property is called **associativity**. It lets separate groups compare their own readings before meeting. Exchanging the order of two candidates also preserves the maximum, which means the order in which groups arrive need not determine the result.

Comparing a value with itself leaves it unchanged. This third property explains why repeating the highest score does not inflate the result. It also makes some coverage errors surprisingly difficult to spot. Reading one part of the input twice can leave the maximum unchanged if the missed region contains only smaller values.

A tree of comparisons can exploit these properties. Eight candidates can become four in one independent round, then two, then one. Seven comparisons are still needed to eliminate seven candidates, but only three rounds depend on the preceding round.

The tree describes a mathematical dependency. Real threads must also make their intermediate candidates visible to the workers that need them. A sound grouping rule and a sound communication rule address different parts of the same calculation.

## Empty positions should never win

An additive reduction can represent an empty group with zero. The maximum of a real score and zero behaves differently. For a score of negative four, zero wins even though the group it represents contains no actual reading.

A value that leaves every real candidate unchanged when combined with it is called an **identity**. For a maximum over finite float32 readings, the most negative finite float32 value can serve that role because no finite reading lies below it.

Write $L$ for that lower endpoint, approximately $-3.4 \times 10^{38}$. For every finite float32 score $a$,

$$
\max(L,a)=a.
$$

The supplied launch places this finite lower endpoint in the result before work begins. It is a very large negative number in magnitude. A small positive float close to zero would instead outrank every negative score.

| Starting candidate | Highest real score | Surviving value |
| --- | --- | --- |
| $0$ | $-4$ | $0$ |
| $-100$ | $-250$ | $-100$ |
| $L$ | $-250$ | $-250$ |

An arbitrary negative constant can look reliable when the scores stay near zero, then win incorrectly when the data moves lower. The full finite range matters because the exercise places no narrow application-specific bound on the scores.

If the highest actual reading equals the lower endpoint itself, equality still gives the correct numerical value. A task asking for a position would need additional information to distinguish a real occurrence from an empty candidate. Here the value alone is sufficient.

## A partly occupied block still matters

The supplied launch groups 256 CUDA threads together and covers as many blocks as the vector requires. For 514 scores, two blocks cover complete regions and a third region contains just two actual readings.

Give the first region a maximum of negative five and the second a maximum of negative three. The final two scores are negative eight and negative one. The last region contains less than one percent of the data and determines the entire answer.

There are 254 remaining thread positions in the final block with no corresponding reading. A position outside the array gives no permission to fetch an input value. A mathematical representation of an empty candidate must also preserve the negative scores that are present.

Several changes to this example reveal different mistakes.

- Lowering the last score to negative nine should move the maximum back to negative three in the second region.
- Raising the first score of the final region to positive two should make that score win regardless of the other negative readings.
- Making every score negative seven should return negative seven, including when most of the last block has no reading.

The first change checks whether earlier regions remain represented. The second checks whether a small final region can take the lead. The third removes variation between real values and makes an invented zero especially easy to detect.

## Sharing candidates within a block

A block contains several warps, groups of thirty-two threads that execute work together. A block of 256 threads therefore has eight warps. Each warp can represent a different collection of candidates, but a block result must account for every collection.

Consider two groups whose highest scores are three and nine. The first group may finish its comparisons before the second has placed nine where it can be read. A worker that observes only three and an old lower value could declare three the winner prematurely.

Shared memory is storage visible to threads in a block. When used for exchanging candidates, it needs an agreement about which stage of the comparison a location currently represents. A block barrier can coordinate participating threads so that earlier writes are visible before dependent work proceeds.

As candidates disappear, the number of useful comparisons falls. A thread with no remaining comparison can still be involved in a collective synchronization point. This distinction is especially important when a block includes both real readings and empty positions.

The same storage can hold different candidates at different times. A value that has already been read by every consumer can give way to a later winner. Overwriting it while another comparison still needs the original candidate risks changing which readings the group actually represents.

## The largest value must survive competing updates

The grid shares a result buffer containing one float. Different blocks can finish at different times, and a higher block number gives no guarantee about when its candidate will arrive.

Take a current result of four and two block winners of seven and eleven. Both groups observe four. Both correctly decide that their own score is larger. The group holding eleven writes first and the group holding seven writes afterward.

The final value becomes seven. Every individual comparison against four was correct, yet the sequence has replaced a stronger observed candidate with a weaker one. A comparison based on an old observation can become invalid before its result takes effect.

A correct running maximum has a useful property called **monotonicity**. As more groups are included, the best score can stay the same or rise. It can never fall. The sequence from four to eleven to seven violates this property.

An atomic update makes a shared change indivisible relative to competing changes to that location. A protected comparison has to account for any stronger candidate that arrived while a worker was preparing its own update. Merely ensuring that each individual float write completes in one piece leaves the stale comparison problem unresolved.

Coordination within a block covers only that block. The result shared across the grid needs a guarantee that remains valid even when different groups reach it concurrently.

## Numerical order and stored bits

A float32 value is represented by a sign, an exponent and a fraction. These bits describe a floating-point number. Treating the same bits as an ordinary integer can give a different ordering, particularly for negative scores.

Consider negative two and negative eight. The larger magnitude of eight corresponds to a larger exponent field. Both encodings have their sign bit set, so comparing their remaining fields in increasing integer order can favor negative eight as the larger encoding.

Numerically, negative two is the higher score. A comparison that happens to work for positive values can therefore fail when both candidates are negative. A group containing both signs introduces another question about how a sign bit is interpreted.

For ordinary finite values, selecting a maximum requires no arithmetic rounding of the winning score. A result of negative eight in place of negative two cannot be explained by a slightly different grouping of rounded additions. The relevant questions concern numerical order, coverage and whether the strongest candidate survived communication.

## Why the highest score is useful in a model

A classifier often turns scores into relative weights by exponentiating them. Large positive scores can produce exponentials too large for the available numerical range. The maximum provides a reference level that can be subtracted from every score.

For scores of $1000,998,995$, the maximum is 1000. Subtracting it gives $0,-2,-5$. The largest exponential is now one and the others are smaller. The relative proportions remain the same because subtracting a common value multiplies every exponential by the same positive factor.

This is the reasoning behind a familiar numerical stabilization in softmax. The maximum itself remains an observed input score, and a later operation can use it as a reference for all positions. Finding a stronger score in even one distant block changes that reference for the entire vector.

A useful check follows from this application. Subtract the proposed maximum from each original reading. Every difference should be nonpositive and at least one should be zero. A positive difference reveals an overlooked larger value. Strictly negative differences everywhere reveal a proposed maximum larger than every real reading.

## Common mistakes to avoid

- **Starting with zero for negative data.** An empty position can outrank the entire array when its candidate is zero.
- **Comparing absolute magnitudes.** Negative two is farther right on the number line than negative eight.
- **Ignoring the final few scores.** A single reading in a partly occupied block can determine the maximum.
- **Trusting an earlier comparison.** Another group can raise the result before a pending replacement takes effect.
- **Returning a winning position.** The destination holds the highest float32 score itself.