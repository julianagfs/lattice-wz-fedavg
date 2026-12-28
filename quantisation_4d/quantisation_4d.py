# %% [markdown]
# # Experiment 1 • Wyner–Ziv quantisation in four dimensions
#
# **Question.** If each block can use the same number of labels and the decoder has the same side information, which of three lattice pairs gives the smallest reconstruction error?
#
# This experiment illustrates the *higher dimensions* remark in the paper. We compare $\mathbb Z^4$, $A_2\oplus A_2$ and $D_4$. Each source block contains **four real numbers**. We either quantise them one by one, in two pairs, or all four together. In each case the encoder sends one label for the whole block.
#
# **How to run.** Use Python 3 with NumPy and Matplotlib. To run the script instead, use `python quantisation_4d.py`. Run the cells in order with Shift + Enter. No external data are needed. The example in Step 6 follows one block. Steps 7–9 repeat the experiment and save the table and plot. Running the notebook again replaces these two files.
#
# We measure distortion of a code, not the loss of a trained model. The second experiment in this repository studies aggregation in federated learning.

# %% [markdown]
# ## 1. Create the source blocks
#
# We draw **one** matrix $H$ with 128 rows and 128 columns. Its entries are independent standard Gaussian samples. In each row, entries 1 to 4 form the first block, entries 5 to 8 the next, and so on. This gives 32 blocks per row and 4,096 blocks in total.
#
# Python counts from zero. The first row of X is X[0]. The first block from the second row of H is X[32]. The seed lets us repeat the same experiment.

# %%
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

# In Jupyter, save files in the working folder. For the script, save beside it.
folder = Path.cwd()
if "__file__" in globals():
    folder = Path(__file__).resolve().parent
elif (folder / "quantisation_4d").is_dir():
    folder = folder / "quantisation_4d"

rng = np.random.default_rng(20261214)
H = rng.standard_normal((128, 128))
L = 4
X = H.reshape(-1, L)    # Keep the entries in row order. Work out the row count.
blocks = len(X)
print("Matrix shape:", H.shape)
print("Block array shape:", X.shape)
print("First source block:", X[0])
assert np.array_equal(X[32], H[1, :4])

# %% [markdown]
# ## 2. Give the decoder an approximation to each block
#
# The encoder sees $X$. The decoder sees $Y$, a nearby vector. In the paper, $Z=X-Y$ is the innovation. We set $\Delta=1$ and generate $Y$ so that $\|X-Y\|_2\leq\Delta$ for every block.
#
# We pick a random direction and a random distance. The fraction of the volume of a four-dimensional ball inside a fraction $t$ of its radius is $t^4$. Taking the fourth root of a uniform number therefore gives a point uniform in volume when combined with the random direction.
#
# We keep both X and Y fixed across all rates and lattices. This test assumes the decoder already has Y. It does not charge for obtaining it.

# %%
Delta = 1.0
rng = np.random.default_rng([20261215, 0])
direction = rng.standard_normal((blocks, L))
direction /= np.linalg.norm(direction, axis=1, keepdims=True)  # Unit length
distance = Delta * rng.random(blocks)**(1 / L)
Y = X + distance[:, None] * direction  # One distance for each row
mismatch = np.linalg.norm(X - Y, axis=1)

print("First side information block:", Y[0])
print("First distance:", mismatch[0])
print("Largest distance:", mismatch.max())
assert mismatch.max() <= Delta

# %% [markdown]
# ## 3. Choose the rate and the scale
#
# The fine lattice is $\Lambda$ and the coarse lattice is $q\Lambda$. Each of the four integer coefficients gives one digit from 0 to $q-1$ after reduction modulo $q$. There are $N=q^4$ labels. The rate in the paper is $R=\log_2(N)/4=\log_2 q$ bits per real coordinate. For the product of two hexagonal lattices, each factor has $q^2$ labels, giving $q^4$ together.
#
# **Example.** At $q=3$ we have 81 labels. The rate is about 1.585 bits per coordinate. A separate fixed-length binary word for one block needs 7 bits, because 6 bits give only 64 labels. The plot uses $R$. The table also reports the rounded cost. All three methods have the same cost at each $q$.
#
# The packing radius is half the distance between nearest lattice points. For these scaled pairs, the paper gives
# $$
# r_{\rm innov}=(q-1)r_{\rm pack},\qquad
# \alpha=\frac{\Delta}{r_{\rm innov}},\qquad
# D=\alpha^2\sigma^2(\Lambda)=C_{\rm innov}(P)\Delta^2 .
# $$
# Here $D$ is the predicted mean squared error per real coordinate. We use the threshold scale, with no extra margin. When $q$ increases, we reduce the scale. The decoder can still tolerate the same innovation bound.

# %%
q_values = list(range(2, 9))  # 2, 3, ..., 8

def scale_for(q, packing_radius):
    innovation_radius = (q - 1) * packing_radius
    return Delta / innovation_radius

def bits_per_block(q):
    return int(np.ceil(np.log2(q**L)))

print("q   labels   rate per coordinate   fixed bits per block")
for q in q_values:
    print(f"{q}   {q**L:6}   {np.log2(q):19.5f}   {bits_per_block(q):20}")

# %% [markdown]
# ## 4. Find the nearest fine lattice point
#
# The functions below do the same operation on many rows at once. They always return **one point per row**.
#
# - $\mathbb Z^4$ rounds each coordinate to the nearest integer.
# - $A_2\oplus A_2$ treats each pair of coordinates as a point in a hexagonal lattice of minimum distance one. It compares the nearest candidate on each of the two neighbouring horizontal lines.
# - $D_4$ requires four integers with an even sum. Start with ordinary rounding. If the sum is odd, move the coordinate with the largest rounding error to its other neighbouring integer. This changes the parity at the smallest extra cost.
#
# For instance, $(0.8,0.1,0.3,0.4)$ rounds to $(1,0,0,0)$, whose sum is odd. The last coordinate has the largest rounding error. The nearest point in $D_4$ is $(1,0,0,1)$.

# %%
height = np.sqrt(3) / 2

def nearest_z4(x):
    return np.floor(x + 0.5)

def nearest_hex_pair(x):
    # Columns 0 and 2 are horizontal. Columns 1 and 3 are vertical.
    a = x[:, 0::2]
    b = x[:, 1::2]
    lower = np.floor(b / height)
    upper = lower + 1

    # Each line j is shifted horizontally by -j/2.
    x0 = np.floor(a + lower / 2 + 0.5) - lower / 2
    x1 = np.floor(a + upper / 2 + 0.5) - upper / 2
    d0 = (a - x0)**2 + (b - height * lower)**2
    d1 = (a - x1)**2 + (b - height * upper)**2

    answer = np.empty_like(x, dtype=float)
    answer[:, 0::2] = np.where(d1 < d0, x1, x0)
    answer[:, 1::2] = height * np.where(d1 < d0, upper, lower)
    return answer

def nearest_d4(x):
    z = nearest_z4(x)
    odd = np.flatnonzero(z.sum(axis=1) % 2)
    residual = x[odd] - z[odd]
    column = np.argmax(np.abs(residual), axis=1)
    z[odd, column] += np.where(x[odd, column] >= z[odd, column], 1, -1)
    return z

print("D4 example:", nearest_d4(np.array([[0.8, 0.1, 0.3, 0.4]])))

# %% [markdown]
# ### Bases and constants from the paper
#
# Each column of $B$ is a basis vector. If $c$ is an integer column, $Bc$ is a lattice point. In the code we store the points in rows, so we multiply on the right by the transpose B.T. The symbol @ means matrix multiplication.
#
# In $D_4$, the fourth coordinate is the sum of the first three plus an even integer. This explains the last row of its basis matrix. The second moments here are **per coordinate**, not normalised by lattice volume.

# %%
B_z4 = np.eye(4)
B_hex = np.array([[1, -0.5, 0, 0],
                  [0, height, 0, 0],
                  [0, 0, 1, -0.5],
                  [0, 0, 0, height]])
B_d4 = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 1, 0],
                 [1, 1, 1, 2]], dtype=float)

# Name, basis, nearest-point rule, packing radius, second moment per coordinate
lattices = [
    ("Z4",    B_z4,  nearest_z4,       1 / 2,          1 / 12),
    ("A2xA2", B_hex, nearest_hex_pair, 1 / 2,          5 / 72),
    ("D4",    B_d4,  nearest_d4,       1 / np.sqrt(2), 13 / 120),
]

for name, B, nearest, packing, moment in lattices:
    print(name, "at q = 2 has scale", scale_for(2, packing))

# %% [markdown]
# ## 5. Add dither, send a label and reconstruct
#
# A *dither* is a random vector known to both sides. To draw one uniformly from the unscaled fine Voronoi cell, we draw uniform basis coefficients between 0 and 1, form the point, then subtract its nearest lattice point. We multiply the result by $\alpha$ to obtain the dither $U$ used by the code.
#
# We use **100 draws for each block**, not 100 Gaussian matrices. Within a lattice we use the same unscaled draws at every rate. The three lattices have different Voronoi cells, so each has its own draws.

# %%
draws = 100

def make_dithers(family_number, B, nearest):
    # The 2 below is part of a fixed seed. It is not the rate parameter q.
    rng = np.random.default_rng([20261215, 0, 0, 2, family_number, 1])
    coefficients = rng.random((blocks, draws, L))
    points = coefficients.reshape(-1, L) @ B.T
    return (points - nearest(points)).reshape(blocks, draws, L)

# %% [markdown]
# The encoder quantises $X+U$ to a point $\alpha Bc$. It sends only the label formed by the residues of the integer coefficients $c$ modulo $q$. For example, at $q=3$ the digits $(1,0,2,1)$ give the label $1\cdot27+0\cdot9+2\cdot3+1=34$.
#
# The decoder recovers the digits and forms one representative $b$. Any point with that label differs from $b$ by a vector in $\alpha q\Lambda$. The decoder chooses the one closest to $Y+U$ and subtracts $U$.
#
# We pass the label as an integer over an error-free channel. Only the simulator keeps the original coefficients to check the answer. The decoder never receives them.

# %%
def encode(x, u, q, alpha, nearest, inverse):
    fine_point = nearest((x + u) / alpha)
    c = np.rint(fine_point @ inverse).astype(np.int64)
    digits = c % q
    label = np.zeros(len(x), dtype=np.int64)
    for j in range(L):
        label = label * q + digits[:, j]
    return label, c

def decode(label, y, u, q, alpha, B, nearest, inverse):
    # Repeated division gives the digits, starting with the last one.
    number = label.copy()
    digits = np.empty((len(label), L), dtype=np.int64)
    for j in [3, 2, 1, 0]:
        digits[:, j] = number % q
        number //= q

    b = alpha * (digits @ B.T)
    shift = nearest((y + u - b) / (q * alpha))
    k = np.rint(shift @ inverse).astype(np.int64)
    recovered_c = digits + q * k
    recovered_point = alpha * (recovered_c @ B.T)
    return recovered_point - u, recovered_c

# %% [markdown]
# ## 6. Follow the first block through the code
#
# Use $D_4$ with $q=2$. There are 16 labels, so one label fits into four bits. The slice X[:1] keeps only the first row. We use its first dither and the corresponding side information.
#
# For the first sample the coefficient vector is $(-1,0,1,0)$. Its residues modulo 2 are $(1,0,1,0)$, since $-1$ and $1$ have the same remainder. The label is $1\cdot8+0\cdot4+1\cdot2+0=10$. Only the four bits 1010 are needed.
#
# Check the two rows of integer coefficients below. If they match, the decoder found the right fine lattice point. Does this mean that it recovered X exactly? Look at the last two lines.

# %%
q = 2
alpha = scale_for(q, 1 / np.sqrt(2))
inverse = np.linalg.inv(B_d4.T)
u = alpha * make_dithers(2, B_d4, nearest_d4)[:1, 0, :]
label, c = encode(X[:1], u, q, alpha, nearest_d4, inverse)
estimate, recovered = decode(label, Y[:1], u, q, alpha, B_d4, nearest_d4, inverse)

print("X:", X[0])
print("Y:", Y[0])
print("Dither:", u[0])
print("Original coefficients: ", c[0])
print("Sent label:", label[0], "or", format(label[0], "04b"), "in binary")
print("Recovered coefficients:", recovered[0])
print("Reconstruction:", estimate[0])
print("Squared error per coordinate:", np.mean((estimate[0] - X[0])**2))
assert np.array_equal(c, recovered)

# %% [markdown]
# ## 7. Repeat for all blocks and all seven rates
#
# Correct decoding leaves the fine quantisation error. We square the four differences and take their mean. We then average over the 4,096 blocks and 100 dither draws. Thus each measured point comes from 409,600 block reconstructions.
#
# For speed, we process 64 source blocks at a time. This does not change the block dimension. We also count how many times the recovered coefficients differ from the originals.

# %%
def measure(q, B, nearest, alpha, unscaled):
    inverse = np.linalg.inv(B.T)
    errors = np.empty((blocks, draws))
    failures = 0
    for start in range(0, blocks, 64):
        end = min(start + 64, blocks)

        # Give each original row its own 100 dither draws.
        x = np.repeat(X[start:end], draws, axis=0)
        y = np.repeat(Y[start:end], draws, axis=0)
        u = alpha * unscaled[start:end].reshape(-1, L)

        label, c = encode(x, u, q, alpha, nearest, inverse)
        assert label.min() >= 0 and label.max() < q**L
        estimate, recovered = decode(label, y, u, q, alpha, B, nearest, inverse)
        failures += np.count_nonzero(np.any(recovered != c, axis=1))
        row_errors = np.mean((estimate - x)**2, axis=1)
        errors[start:end] = row_errors.reshape(-1, draws)
    return errors, failures

# %% [markdown]
# ## 8. Compare the measurements with the paper
#
# We calculate each prediction separately from the reconstructed data. Substituting the three packing radii and moments into the formula in Step 3 gives
# $$
# D_{\mathbb Z^4}=\frac{1}{3(q-1)^2},\quad
# D_{A_2\oplus A_2}=\frac{5}{18(q-1)^2},\quad
# D_{D_4}=\frac{13}{60(q-1)^2}.
# $$
#
# The table also reports a standard error. For each of the 100 draws we average over the whole matrix. We divide the sample standard deviation of these 100 means by $\sqrt{100}$. This describes variation due to dither for the fixed X and Y.

# %%
results = []
for family_number, lattice in enumerate(lattices):
    name, B, nearest, packing, moment = lattice
    unscaled = make_dithers(family_number, B, nearest)
    for q in q_values:
        alpha = scale_for(q, packing)
        errors, failures = measure(q, B, nearest, alpha, unscaled)
        measured = errors.mean()
        predicted = alpha**2 * moment
        means = errors.mean(axis=0)
        standard_error = means.std(ddof=1) / np.sqrt(draws)
        bits = bits_per_block(q)
        results.append({
            "q": q, "index": q**L, "rate_bits_per_coordinate": np.log2(q),
            "fixed_bits_per_block": bits, "fixed_bits_per_coordinate": bits / L,
            "fixed_bits_per_matrix": bits * blocks, "lattice": name, "alpha": alpha,
            "measured_mse": measured, "predicted_mse": predicted,
            "relative_difference_percent": 100 * (measured / predicted - 1),
            "standard_error": standard_error, "decoding_errors": failures,
        })

results.sort(key=lambda row: row["q"])
print(" q   lattice   measured    predicted   decoding errors")
for row in results:
    print(f'{row["q"]:2}   {row["lattice"]:7}  {row["measured_mse"]:.7f}   '
          f'{row["predicted_mse"]:.7f}   {row["decoding_errors"]:5}')
print("Block decodings:", len(results) * blocks * draws)
assert sum(row["decoding_errors"] for row in results) == 0

with (folder / "results.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)

# %% [markdown]
# ## 9. Read the plot
#
# Move from left to right to increase the rate. Compare markers at the **same horizontal position** to see the effect of the lattice. Lower means less distortion. We use a logarithmic vertical axis so that the three sets of points remain visible at the higher rates.
#
# Markers show measurements. Lines connect predictions at the seven tested values of $q$. They are not the classical Wyner–Ziv rate–distortion function.

# %%
fig, ax = plt.subplots(figsize=(7, 4.5))
styles = [
    ("Z4",    r"$\mathbb{Z}^4$",        "#984806", "s", "--"),
    ("A2xA2", r"$A_2\oplus A_2$", "#00756A", "^", "-."),
    ("D4",    r"$D_4$",            "#204AA3", "o", "-"),
]

rates = np.log2(q_values)
for name, title, colour, marker, line in styles:
    rows = [row for row in results if row["lattice"] == name]
    theory = [row["predicted_mse"] for row in rows]
    measured = [row["measured_mse"] for row in rows]
    ax.plot(rates, theory, color=colour, linestyle=line, label=title)
    ax.scatter(rates, measured, marker=marker, edgecolors=colour,
               facecolors="white", linewidths=1.5, zorder=3)

ax.set_yscale("log")
ax.set_xticks(rates, [f"{r:.3f}".rstrip("0").rstrip(".") for r in rates])
ticks = [0.004, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
ax.set_yticks(ticks, [str(tick) for tick in ticks])
ax.set_xlabel(r"Rate $R=\log_2 q$ (bits per real coordinate)")
ax.set_ylabel("Mean squared error per real coordinate")
ax.grid(axis="y", color="0.9")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(folder / "distortion_rate.png", dpi=165)
plt.show()

# %% [markdown]
# ### What does this tell us?
#
# At $q=2$ each block has 16 possible labels. The measured errors per coordinate are about 0.3334, 0.2780 and 0.2169. The $D_4$ pair gives the smallest error of these three at every tested rate. Its predicted distortion divided by that of the hexagonal product is $(13/60)/(5/18)=0.78$ for every $q$.
#
# The three curves have the same factor $1/(q-1)^2$. The difference comes from the innovation–distortion coefficient of the pair. This comparison does not prove that $D_4$ is optimal over all four-dimensional nested pairs. The absence of observed decoding errors is a check of the implementation, not a proof of the decoding condition.
