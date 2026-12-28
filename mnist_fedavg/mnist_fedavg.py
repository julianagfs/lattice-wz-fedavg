# %% [markdown]
# # Experiment 2 • Direct coding or Wyner–Ziv in one FedAvg round on MNIST?
#
# **The question.** If a server has already decoded one client's update, can it use that information to reconstruct the other four more accurately, without sending more bits?
#
# FedAvg stands for federated averaging. Each client trains a copy of the same model on its own images. The server averages the changes to the model, not the images.
#
# This is the application in *Nested Lattice Design for Wyner–Ziv Coding with an Application to Federated Learning*. We test the paper's formula for the mean squared error (MSE) of a **weighted average**. Here all five weights are $1/5$. We use the same two-dimensional hexagonal lattice in both methods.
#
# - **Direct:** decode each of five messages on its own.
# - **Wyner–Ziv (WZ):** decode client 1 directly. Use its reconstructed update as **side information** when decoding clients 2 to 5. All five updates count in the average.
#
# Each dot is one way to share **the same 5,000 images**. The eleven dots are not eleven successive rounds. We measure the effect of compression, not classification accuracy or convergence.
#
# **How to run.** Open this notebook in Jupyter with Python 3. Run the cells in order with Shift + Enter. You need NumPy and Matplotlib. To see only the plot from the saved results, run step 1 and then step 11. No download is needed for that shortcut.

# %% [markdown]
# ## 1. Choose the folder
#
# The notebook and the script use the same calculations. Both put the output files next to the notebook when you start in its folder or at the root of the repository.

# %%
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

folder = Path.cwd()
if "__file__" in globals():  # Running the Python script
    folder = Path(__file__).resolve().parent
elif (folder / "mnist_fedavg").is_dir():
    folder = folder / "mnist_fedavg"

print("Results folder:", folder.name)

# %% [markdown]
# ## 2. Select the images
#
# [MNIST](https://github.com/cvdfoundation/mnist) contains images of handwritten digits. An image has $28\times28$ pixels. Its **class** is the digit in the picture, from 0 to 9. This is different from the message label we send later.
#
# We use only the training files. The first run downloads about 10 MB from the CVDF mirror. If you already have the two original compressed files, put them in the **data** folder next to this notebook. The code checks each file before reading it. The first 16 bytes of the image file and the first 8 bytes of the class file are headers.
#
# For each digit, take its first 500 images in the original order. Give images 1 to 100 to client 1, 101 to 200 to client 2, and so on. Each client starts with 100 examples of every digit, hence 1,000 in total. In Python, the first row has index 0.

# %%
import gzip
import hashlib
from urllib.request import urlopen

data = folder / "data"
data.mkdir(exist_ok=True)
mirror = "https://storage.googleapis.com/cvdf-datasets/mnist/"

def read_mnist(name, checksum, header):
    path = data / name
    if path.exists():
        raw = path.read_bytes()
    else:
        print("Downloading", name)
        with urlopen(mirror + name, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Check the MNIST training file: " + name)
    if not path.exists():
        path.write_bytes(raw)
    return np.frombuffer(gzip.decompress(raw), dtype=np.uint8, offset=header)

images = read_mnist("train-images-idx3-ubyte.gz",
    "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609", 16)
images = images.reshape(60000, 784)
digits = read_mnist("train-labels-idx1-ubyte.gz",
    "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c", 8)

groups = []
for digit in [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]:
    indices = np.flatnonzero(digits == digit)[:500]
    groups.append(indices.reshape(5, 100))
initial = np.concatenate(groups, axis=1)  # One row per client
print("Shape of the index table:", initial.shape)
print("Client 1, counts for digits 0 to 9:", np.bincount(digits[initial[0]]))

# %% [markdown]
# ## 3. Change who sees which digits
#
# We keep client 1 fixed. Each of the other clients always has 1,000 images, but the mix of digits changes. We start from the original split every time.
#
# 1. Clients 2 and 3 swap $b$ images of each odd digit for $b$ of each even digit. Clients 4 and 5 do the same. At $b=20$, client 2 has 120 of each even digit and 80 of each odd digit. At $b=100$ it sees only even digits.
# 2. With $b=100$, clients 2 and 4 now trade $e$ examples of 4 and 6 for $e$ examples of 0 and 2, respectively. Clients 3 and 5 trade 5 and 7 for 1 and 3.
#
# The numbers $b$ and $e$ count images. Neither is the horizontal coordinate in our plot.

# %%
splits = [
    (0, 0), (20, 0), (40, 0), (60, 0), (80, 0), (100, 0),
    (100, 40), (100, 80), (100, 120), (100, 160), (100, 200)
]

def swap(rows, client_a, client_b, digit_a, digit_b, count):
    A = rows[client_a - 1]
    B = rows[client_b - 1]
    # Take the first 'count' matching positions on each side.
    left = np.flatnonzero(digits[A] == digit_a)[:count]
    right = np.flatnonzero(digits[B] == digit_b)[:count]
    assert len(left) == len(right) == count
    saved = A[left].copy()
    A[left] = B[right]
    B[right] = saved

def share_images(b, e):
    rows = initial.copy()
    for odd, even in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 0)]:
        swap(rows, 2, 3, odd, even, b)
        swap(rows, 4, 5, odd, even, b)
    if e > 0:
        swap(rows, 2, 4, 4, 0, e)
        swap(rows, 2, 4, 6, 2, e)
        swap(rows, 3, 5, 5, 1, e)
        swap(rows, 3, 5, 7, 3, e)
    assert np.array_equal(rows[0], initial[0])
    assert np.array_equal(np.sort(rows.ravel()), np.sort(initial.ravel()))
    return rows

for number in [1, 6, 11]:
    b, e = splits[number - 1]
    print(f"Split {number}. Counts for digits 0 to 9")
    for client, row in enumerate(share_images(b, e), start=1):
        print("Client", client, np.bincount(digits[row], minlength=10))

# %% [markdown]
# ## 4. Train each client once
#
# A client turns each image into 784 brightness values between 0 and 1. Its model is a matrix $W$ with 10 rows, one for each digit, and 784 columns. There is no bias term. Multiplying by the weights gives ten scores. The *softmax* function turns those scores into probabilities. The loss for an image is $-\log p_y$, where $p_y$ is the probability of its correct digit.
#
# Every client starts from $W_0=0$ and takes five gradient steps of size $0.1$. Each step uses all 1,000 local images. The update in the paper is $h^{(k)}=W_5^{(k)}-W_0$, so here it equals the final local weights. We group adjacent coordinates in each row into pairs. We store $(x,y)$ as $x+iy$, written as **x + 1j*y** in Python. Its absolute value is the length of the block.
#
# The result has five rows and $7840/2=3920$ columns. Entry $i$ of row $k$ is block $h_i^{(k)}$. The uncompressed FedAvg update is the average of the five rows.

# %%
def train_client(indices):
    pixels = images[indices] / 255.0
    correct = np.eye(10)[digits[indices]]  # One 1 in the correct column
    W = np.zeros((10, 784))
    for step in range(5):
        scores = pixels @ W.T  # @ is matrix multiplication, .T is transpose
        scores -= scores.max(axis=1, keepdims=True)  # Avoid large exponentials
        weights = np.exp(scores)
        probabilities = weights / weights.sum(axis=1, keepdims=True)
        gradient = (probabilities - correct).T @ pixels / len(indices)
        W -= 0.1 * gradient

    pairs = W.reshape(3920, 2)
    return pairs[:, 0] + 1j * pairs[:, 1]

def train_all(rows):
    return np.array([train_client(row) for row in rows])

H = train_all(initial)
print("Clients and blocks per client:", H.shape)
print("Example block from client 1:", H[0, 180])

# %% [markdown]
# ## 5. Give the same label to points in the same coset
#
# Use the paper's Eisenstein lattice with $\omega=(-1+i\sqrt{3})/2$. The fine points are $p+j\omega$. Their horizontal and vertical coordinates are $p-j/2$ and $j\sqrt{3}/2$. For each input, first find the nearest point on the row below it, then on the row above it. Pick the closer of the two.
#
# The coarse lattice is $(5+2\omega)\mathbb Z[\omega]$. Its index is $5^2-5\cdot2+2^2=19$. We represent each coset by a number from 0 to 18. The rule is $(p+7j)\bmod 19$ because $5+2\cdot7$ and $7^2+7+1$ are multiples of 19.
#
# **Direct coding** uses a list of 19 points. The rings of squared radius 0, 1, 3 and 4 contain $1+6+6+6=19$ points in total, one for each label. **WZ coding** can use any fine point. Its label tells us the coset, but we still need side information to choose the point.

# %%
height = np.sqrt(3) / 2
omega = -0.5 + 1j * height
coarse = 5 + 2 * omega

def nearest(z):
    j = np.floor(z.imag / height)
    lower = np.rint(z.real + j / 2) + j * omega
    j = j + 1
    upper = np.rint(z.real + j / 2) + j * omega
    return np.where(np.abs(z - lower) <= np.abs(z - upper), lower, upper)

def label(point):
    j = np.rint(point.imag / height).astype(np.int64)
    p = np.rint(point.real + j / 2).astype(np.int64)
    return (p + 7 * j) % 19

table = np.full(19, np.nan, dtype=complex)
for p in range(-2, 3):
    for j in range(-2, 3):
        if p*p - p*j + j*j <= 4:
            table[(p + 7*j) % 19] = p + j * omega

assert np.array_equal(label(table), np.arange(19))
print("The direct point for label 5 is", table[5])
print("Another point with this label is", -2 + omega)

# %% [markdown]
# ## 6. Follow eight coordinates all the way to one 17-bit word
#
# This small example uses scale 1. It is separate from the MNIST measurements. Four pairs of coordinates give four fine points. For the second pair the quantiser selects $-2+\omega$. Its label is $(-2+7)\bmod 19=5$. The point $-2+\omega$ has squared norm 7, so it is outside the direct list. The direct point for label 5 is $-2\omega$. Their difference is $\omega(5+2\omega)$, so both have the same WZ label.
#
# Four labels, such as $(2,5,0,1)$, form a single base-19 number
# $$
# 2\cdot19^3+5\cdot19^2+0\cdot19+1=15524.
# $$
# We need 17 bits for all four because $2^{16}<19^4<2^{17}$. This step groups **messages**, not vectors. Each quantisation is still two-dimensional.
#
# The paper's rate is $R=\log_2(19)/2$ bits per real coordinate. Our binary format uses $17/8=2.125$. Each client sends 980 words, or 16,660 bits. Both methods send **83,300 update bits**, including client 1. We simulate an error-free channel by passing the integer words to the decoder. We do not count Python memory, network headers, shared seeds or the cost of agreeing on the scales.

# %%
def pack(labels):
    # The last axis contains the labels of one client. Never mix clients.
    assert labels.shape[-1] % 4 == 0
    groups = labels.reshape(*labels.shape[:-1], -1, 4)
    words = np.zeros(groups.shape[:-1], dtype=np.int64)
    for position in range(4):
        words = 19 * words + groups[..., position]
    assert words.min() >= 0 and words.max() < 19**4
    return words

def unpack(words):
    remaining = words.copy()
    labels = np.empty((*words.shape, 4), dtype=np.int64)
    for position in [3, 2, 1, 0]:
        labels[..., position] = remaining % 19  # Last base-19 digit
        remaining //= 19                       # Remove that digit
    return labels.reshape(*words.shape[:-1], -1)

example = np.array([1.9+0.1j, -2.4+0.8j, 0.1-0.1j, 1.1+0.1j])
dither = np.array([0.2, -0.1+0.1j, 0.2j, -0.2])
points = nearest(example + dither)
labels = label(points)
word = pack(labels)
print("Four labels:", labels)
print("Integer:", word[0], "   17 bits:", format(word[0], "017b"))
print("Recovered labels:", unpack(word))
assert word[0] == 15524 and np.array_equal(unpack(word), labels)
print("Bits per round:", 5 * (3920 // 4) * 17)

# %% [markdown]
# ## 7. Measure the difference between clients and choose the scales
#
# For each split we measure two quantities **before compression**.
# - $a$ is the length of the largest block among all five updates. We do not divide the data by this number during training.
# - $\Delta$ is the largest distance between a block of clients 2 to 5 and the corresponding block of client 1. We plot $x=\Delta/a$. Small $x$ means that even the largest mismatch is small compared with $a$.
#
# **Direct scale.** The unscaled fine Voronoi cell is $V$. After adding a dither and quantising, the lattice point differs from $X/\alpha_d$ by a sum of two vectors from $V$. Both vectors lie in $V$, so their midpoint is in $V$ by convexity. Their sum therefore lies in $2V$. The first points outside our list have norm $\sqrt7$. For example, the closest point of $2V$ to $(5/2,\sqrt3/2)$ is $(1,1/\sqrt3)$, at distance $\sqrt{7/3}$. The other points on that ring have the same distance by symmetry. Thus $\alpha_d=a/\sqrt{7/3}$ keeps the direct output in the list almost surely.
#
# **WZ scale.** Client 1 uses the direct scale. Its reconstruction error is bounded by $\Gamma=\alpha_d/\sqrt3$ per block, since the fine covering radius is $1/\sqrt3$. The server has this reconstruction, not the original. The triangle inequality gives $\|X-Y\|\leq\Delta+\Gamma$. For $5+2\omega$ the paper's formula gives $r_{\rm innov}=(19-5)/(2\sqrt{19})=7/\sqrt{19}$. We use the threshold $\alpha=(\Delta+\Gamma)/r_{\rm innov}$ with no extra margin.
#
# **What this test assumes.** The simulator sees all updates to calculate the two maxima. They are not obtained for free in a deployed system. The comparison fixes only the budget for transmitting the updates.

# %%
radius = 7 / np.sqrt(19)

def choose_scales(H):
    a = np.max(np.abs(H))
    delta = np.max(np.abs(H[1:] - H[0]))
    direct_scale = a / np.sqrt(7 / 3)
    gamma = direct_scale / np.sqrt(3)
    wz_scale = (delta + gamma) / radius
    return a, delta, direct_scale, wz_scale

a, delta, direct_scale, wz_scale = choose_scales(H)
print("Largest block length a:", a)
print("Largest mismatch Delta:", delta)
print("First horizontal coordinate:", delta / a)
print("Direct and WZ scales:", direct_scale, wz_scale)

# %% [markdown]
# ## 8. Send the messages and reconstruct the updates
#
# A *dither* is a random shift known to both client and server. We first draw a uniform vector in a fundamental parallelogram and subtract its nearest lattice point. This gives a uniform shift $U$ in the unscaled fine Voronoi cell. We draw a separate shift for every block and client.
#
# Dividing the block by its scale lets us use one lattice table throughout. This is equivalent to scaling the lattice and the dither. With scale $\alpha$, the client quantises $X/\alpha+U$. It needs no side information. We transmit the labels of its points as 17-bit words.
#
# For direct coding, the decoder reads the point from the table. For WZ, the table gives a representative $b$. The server looks for the point in $b+(5+2\omega)\mathbb Z[\omega]$ nearest to $Y/\alpha+U$. Both methods subtract the shift and multiply by the scale. The paper calls decoding correct when we recover the **fine point**, even if the reconstructed block still differs from $X$.

# %%
def draw_dithers(rng, shape):
    numbers = rng.random((*shape, 2))
    T = numbers[..., 0] + omega * numbers[..., 1]
    return T - nearest(T)

def encode(X, U, scale):
    points = nearest(X / scale + U)
    words = pack(label(points))
    return words, points  # Only the words are transmitted.

def decode_direct(words, U, scale):
    received = table[unpack(words)]
    return scale * (received - U), received

def decode_wz(words, U, scale, Y):
    b = table[unpack(words)]
    target = Y / scale + U
    received = b + coarse * nearest((target - b) / coarse)
    return scale * (received - U), received

# Continue the example from step 6. Only the server uses the approximation.
Y_example = np.array([1.8+0.1j, -2.3+0.7j, 0.0, 1.0])
estimate, recovered = decode_wz(word, dither, 1, Y_example)
assert np.allclose(recovered, points)
print("Second point chosen by the WZ decoder:", recovered[1])
print("Second block after subtracting the dither:", estimate[1])

# %% [markdown]
# ## 9. Calculate one dot
#
# In the direct case, average all five directly reconstructed updates. For WZ, keep the reconstruction of client 1. Use it as $Y$ for the four remaining clients. The auxiliary update enters the average **once**. Only the simulator compares the recovered points with the points sent.
#
# For each method, subtract the original average from the reconstructed average, square the length of that error and add over all blocks. This is the squared error of the entire aggregate, not the mean error of the five clients. We repeat only the compression 100 times. The five updates are fixed. Both methods use the same unscaled dither draws.
#
# The vertical coordinate is the **ratio of two means**. We first average each method's 100 squared errors, then divide WZ by direct.
#
# **Link to the paper.** With independent, centred errors, each client's variance is multiplied by its squared weight $(1/5)^2$. A direct client contributes a term proportional to $\alpha_d^2$, a WZ client one proportional to $\alpha^2$. The common factors cancel, so the predicted ratio is
# $$
# \frac{\alpha_d^2+4\alpha^2}{5\alpha_d^2}.
# $$
# We use this only to check the simulation. The measured ratio comes from actual reconstructions.

# %%
def one_draw(H, U, direct_scale, wz_scale):
    original_mean = H.mean(axis=0)

    words, sent = encode(H, U, direct_scale)
    direct, received = decode_direct(words, U, direct_scale)
    assert np.allclose(sent, received), "Direct point outside the table"
    Y = direct[0]

    words, sent = encode(H[1:], U[1:], wz_scale)
    others, received = decode_wz(words, U[1:], wz_scale, Y)
    assert np.allclose(sent, received), "Wrong WZ point"

    direct_mean = direct.mean(axis=0)
    wz_mean = (Y + others.sum(axis=0)) / 5
    direct_error = np.sum(np.abs(direct_mean - original_mean)**2)
    wz_error = np.sum(np.abs(wz_mean - original_mean)**2)
    return direct_error, wz_error

def measure(H):
    a, delta, direct_scale, wz_scale = choose_scales(H)
    rng = np.random.default_rng(20261214)  # Same sequence for each split
    errors_direct = []
    errors_wz = []
    for draw in range(100):
        U = draw_dithers(rng, H.shape)
        d, w = one_draw(H, U, direct_scale, wz_scale)
        errors_direct.append(d)
        errors_wz.append(w)

    mse_direct = np.mean(errors_direct)
    mse_wz = np.mean(errors_wz)
    predicted = (1 + 4 * (wz_scale / direct_scale)**2) / 5
    return [a, delta, direct_scale, wz_scale, mse_direct, mse_wz,
            delta / a, mse_wz / mse_direct, predicted]

first = measure(H)
print(f"First split: x = {first[6]:.6f}, y = {first[7]:.6f}")
print(f"Prediction: {first[8]:.6f}")

# %% [markdown]
# ## 10. Repeat for the other ten splits
#
# For each new split we go back to the same zero model. The auxiliary client's images and original update stay fixed. Its **reconstruction** may still change because we calculate the direct scale again for each split.
#
# The first split should give about $(0.4774,0.7294)$. This means that WZ used the same number of update bits as direct coding and had about 73% of its aggregation MSE in that split.

# %%
rows = [[1, 0, 0] + first]
for number, (b, e) in enumerate(splits[1:], start=2):
    updates = train_all(share_images(b, e))
    assert np.allclose(updates[0], H[0])
    rows.append([number, b, e] + measure(updates))

with open(folder / "results.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["split", "b", "e", "a", "Delta", "alpha_direct", "alpha_wz",
                     "mse_direct", "mse_wz", "delta_over_a", "ratio", "prediction"])
    writer.writerows(rows)

print("Split    b    e    Delta/a   Measured   Predicted")
for row in rows:
    number, b, e = row[:3]
    x, ratio, prediction = row[-3:]
    print(f"{number:5} {b:4} {e:4} {x:10.5f} {ratio:10.5f} {prediction:11.5f}")

# %% [markdown]
# ## 11. Read the graph
#
# Each dot comes from a different split. Its position is measured from the updates and the reconstructed averages. The first split is not the leftmost dot. From split 1 to split 2, $\Delta$ grew, but $a$ grew proportionally more.
#
# - **Below the horizontal line** the measured WZ error is smaller. Above it the direct error is smaller.
# - **The vertical line** is the predicted point of equal MSE for this code and choice of scales. In the paper's comparison, setting $\alpha_s=\alpha_d$ makes the upper endpoint $\alpha_d$. Substituting $\alpha=\alpha_d$ in step 7 gives
# $$
# \frac{\Delta}{a}=\frac{7/\sqrt{19}-1/\sqrt{3}}{\sqrt{7/3}}\approx 0.67335.
# $$
#
# Look at splits 8 and 9. They lie on opposite sides of the predicted change. WZ gave the smaller MSE in eight of the eleven splits. These splits share images and are not independent trials. This test does not establish a general advantage for other datasets, client choices or training rounds.

# %%
# For the saved plot, only steps 1 and 11 are needed.
results = np.genfromtxt(folder / "results.csv", delimiter=",", names=True)
x = results["delta_over_a"]
y = results["ratio"]
limit = (7 / np.sqrt(19) - 1 / np.sqrt(3)) / np.sqrt(7 / 3)

plt.figure(figsize=(6.4, 4))
plt.scatter(x, y, color="black", s=32, zorder=3)
plt.axhline(1, color="0.4", linestyle="--", linewidth=1)
plt.axvline(limit, color="0.4", linestyle=":", linewidth=1.3)
plt.xlabel(r"$\Delta/a$", fontsize=14)
plt.ylabel(r"$\mathrm{MSE}_{\mathrm{WZ}}/\mathrm{MSE}_{\mathrm{direct}}$", fontsize=14)
plt.xticks([0.40, 0.45, 0.50, 0.55, 0.60, limit, 0.75],
           ["0.40", "0.45", "0.50", "0.55", "0.60", f"{limit:.3f}", "0.75"])
plt.tight_layout()
plt.savefig(folder / "mismatch.png", dpi=180)
plt.show()
