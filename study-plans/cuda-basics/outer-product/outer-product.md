# Outer Product

An outer product pairs every entry of one vector with every entry of another and preserves each individual product in a matrix. Two short lists can therefore produce a much larger output. The GPU can assign a separate thread to each pair, with many threads sharing the same input values while writing different destinations.

The main distinction from matrix multiplication is what happens to the products. A dot product combines several products into a single total. An outer product keeps all the pairings visible. This gives the output a structure you can use to check both the arithmetic and the arrangement of threads.

## How two vectors define a rectangle

Let $a$ contain $M$ values and $b$ contain $N$ values. Each position of the first vector identifies one row, and each position of the second vector identifies one column. The entry where row $i$ meets column $j$ is

$$
C_{ij} = a_i b_j
$$

The notation $a \otimes b$ is often used for this operation on vectors. Its result has shape $(M,N)$. There is no requirement that the lengths agree because the two indices can vary independently.

For an example, consider a list of quantities and a list of prices per unit. Each quantity can be combined with every possible price. A row answers what a fixed quantity would cost at different prices. A column answers what different quantities would cost at a fixed price.

If there are three quantities and four prices, the table has twelve entries. No individual quantity needs a preferred price partner. That is why treating the lists as matched pairs would leave most of the requested comparisons missing.

## A worked rectangle with signs and fractions

For a numerical example choose the two vectors

$$
a = (3,-2,0.5), \qquad b = (4,0,-6,2)
$$

The first value of $a$ multiplies every value in $b$ by three. The second reverses the sign of each nonzero value and doubles its magnitude. The third halves each value. The resulting matrix has three rows and four columns.

| Row | Multiplier | Values across the row |
| --- | --- | --- |
| 0 | 3 | 12, 0, $-18$, 6 |
| 1 | $-2$ | $-8$, 0, 12, $-4$ |
| 2 | 0.5 | 2, 0, $-3$, 1 |

The value at $(1,2)$ comes from multiplying negative two by negative six, giving positive twelve. The value at $(2,1)$ uses one half and zero, giving zero. These two coordinates use the same pair of index numbers in opposite roles, yet the answers differ.

The first and second rows both contain twelve, but those values come from different pairs. One uses two positive factors and the other two negative factors. The row and column identify the pair even when the resulting number appears more than once.

A useful hand check is to read down the final column. The last entry of $b$ is two, so the entire column should be twice the first vector. The sequence six, negative four and one agrees with the table.

## What changes when one factor changes

Each row is a scaled copy of $b$. Each column is a scaled copy of $a$. These two views give strong predictions about what should happen after changing a single input.

Change the second entry of $a$ from negative two to negative three. Only row one changes, becoming $(-12,0,18,-6)$. The zero stays at column one because the second vector still contributes a zero there.

Now return to the original inputs and change the last entry of $b$ from two to five. Only the last column changes, becoming $(15,-10,2.5)$. Every other column retains its original values.

- **An edit to the first vector** can affect a whole row because each column uses that same first factor.
- **An edit to the second vector** can affect a whole column because each row uses that same second factor.
- **A zero in either vector** produces a complete row or column of zeros for ordinary finite inputs.

These predictions give a way to inspect a large result without checking thousands of independent products. A change that appears along the wrong axis points toward exchanged roles for the vectors. A change limited to one cell suggests that the calculation has missed other pairings.

## Why the order of the vectors matters

Multiplying two numbers gives the same value in either order. It is tempting to conclude that exchanging the two whole vectors should leave the outer product unchanged. The numerical factors still pair up, but their positions change.

For the example, exchanging the inputs produces four rows of three entries. The first row is four times the original first vector, giving twelve, negative eight and two. This is precisely the first column of the original matrix.

The same relationship holds throughout the rectangle.

$$
(b \otimes a)_{ji} = b_j a_i = a_i b_j = (a \otimes b)_{ij}
$$

The reversed outer product is the transpose of the original one. With unequal vector lengths even the shapes differ. With equal lengths the shape stays the same, and a mistaken exchange can be harder to detect.

Using the same vector twice creates a symmetric result. Such a test checks arithmetic but cannot reveal an exchange of the two input roles. Two different vectors with unequal lengths provide a stronger check of the intended orientation.

## Relating the outer product to matrix multiplication

A vector with $M$ entries can be viewed as a matrix with $M$ rows and one column. A second vector with $N$ entries can be viewed as a matrix with one row and $N$ columns. Their matrix product has shape $(M,N)$ with a shared dimension of one.

Each output dot product then contains exactly one term. The only feature of the chosen row meets the only feature of the chosen column, producing $a_i b_j$. This is the outer product again.

The connection also works in the other direction. A general matrix multiplication can be understood as a sum of outer products. For a fixed feature, take the column of feature values from the first matrix and the row of corresponding weights from the second. Their outer product gives the contribution of that feature to every output entry.

For example, two feature values of three and negative two paired with weights four and one produce rows $(12,3)$ and $(-8,-2)$. A second feature would produce another rectangle of contributions. Adding the two rectangles entry by entry would combine both features into the final scores.

This view explains why one feature is enough for the present operation. Both supplied vectors already describe a complete set of factors for a single rectangle. There are no additional feature contributions to accumulate.

## Locating one result in memory

The input vectors are stored consecutively. Selecting the factor for row two means looking at the third value of the first vector. Selecting the factor for column three means looking at the fourth value of the second.

The destination is a flat row major buffer. Each row occupies $N$ positions, so there are $iN$ elements in the complete rows before row $i$. Moving across by $j$ columns gives

$$
\text{destination offset} = iN + j
$$

For the three by four example, row two begins at offset eight. Column three of that row lies at offset eleven, the final valid position. The two factors live at offsets two and three in their own much shorter buffers.

| Output coordinate | Input offsets in order | Destination offset |
| --- | --- | --- |
| $(0,3)$ | 0 and 3 | 3 |
| $(1,2)$ | 1 and 2 | 6 |
| $(2,0)$ | 2 and 0 | 8 |
| $(2,3)$ | 2 and 3 | 11 |

The destination offset can easily exceed the length of either input. Reusing it as an input position would therefore be unsafe. The first row can disguise this mistake for the second vector because its column numbers and destination offsets happen to agree.

## How a block covers the pairs

The starter arranges threads into blocks of sixteen positions across and sixteen down. A block covers a rectangular set of possible pairs. Moving horizontally changes the second factor, while moving vertically changes the first.

For vectors of lengths 19 and 18, the output has 19 rows and 18 columns. Two blocks across and two blocks down cover the rectangle. The upper left block contains every pairing between the first sixteen entries of both vectors.

The upper right block covers the same sixteen first factors with the final two second factors. The lower left covers the final three first factors with the first sixteen second factors. The lower right contains the remaining six pairs.

| Region | Number of pairs |
| --- | --- |
| First sixteen rows and columns | 256 |
| Remaining columns in the first sixteen rows | 32 |
| Remaining rows in the first sixteen columns | 48 |
| Final corner | 6 |

Together these groups contain 342 pairs, the product of the two vector lengths. The thread for row 18 and column 17 owns the final destination at offset 341. Moving one position farther right would request an entry beyond the second vector. Moving one position down would exceed the first.

These two failure modes are independent. A valid first factor cannot make a missing second factor safe to read. The same applies in reverse, even when the available factor happens to be zero and the mathematical result might seem easy to predict.

## Repeated reads and independent writes

A full patch of sixteen by sixteen outputs uses sixteen first factors and sixteen second factors. These 32 distinct input values participate in 256 separate products. The difference between the number of distinct inputs and the number of uses is a source of potential reuse.

A warp of 32 threads spans two local rows in this block shape. The first sixteen lanes can request the same first factor together with sixteen consecutive second factors. The next sixteen request a different first factor and the same sequence of second factors.

Repeated reads are safe because the input values stay unchanged. Several threads can use the same number without coordinating an update. Every destination has a unique row and column, so the writes are independent even when the source values overlap heavily.

Nearby requests and repeated addresses can be served efficiently by the memory system. The exact amount of traffic depends on the hardware and caching. Counting two input uses per product gives a description of the arithmetic demand, while counting the distinct values in a patch describes an opportunity to reduce repeated transfers.

## Why the output can dominate the cost

The two input vectors together contain $M+N$ values. The output contains $MN$. When both vectors grow, the rectangle can require much more storage than the lists that define it.

At lengths of 4096 each, the inputs together contain 8192 float32 values, occupying 32768 bytes. The result contains 16777216 values. At four bytes each, the destination occupies 67108864 bytes, or 64 mebibytes.

Even a device that reused every input perfectly would still need to write the complete rectangle. Each output requires only one multiplication, so the amount of data written can be a major part of the cost. The task explicitly requests a materialized matrix, meaning that every pair needs a place in the supplied buffer.

The scaled row structure can be useful in other settings where a later calculation needs only the factors. Here that structure is most valuable as a way of checking the result while respecting the required output format.

## A structural check using four corners

Choose two rows and two columns of an outer product. Multiplying the entries at opposite corners of the resulting rectangle gives the same mathematical product along either diagonal. Both diagonals use each of the two row factors and each of the two column factors once.

In the worked example, rows zero and one and columns zero and two give the four values twelve, negative eighteen, negative eight and twelve. One diagonal gives $12 \times 12 = 144$. The other gives $(-18) \times (-8) = 144$.

This property follows from the shared factors and is one way to recognize a matrix of rank at most one. A nonzero outer product has all its rows proportional to a common vector. An all zero result has rank zero.

Rounding can cause small discrepancies for general float32 inputs, and a transposed result still has this property. Combine the check with a known coordinate and the expected shape to distinguish correct structure from correct placement.

## Common mistakes to avoid

- **Pairing only equal indices.** Most combinations disappear when the vectors are treated as matched lists.
- **Summing the products.** A single total loses the separate result required at every coordinate.
- **Exchanging vector roles.** The output becomes a transpose even though individual multiplications commute.
- **Using the destination offset for an input.** A valid matrix location can lie far beyond either vector.
- **Guarding only one axis.** A thread can have a valid row factor and an invalid column factor.
- **Skipping a zero row.** The destination still needs a stored zero at every position in that row.