import numpy as np

# -------------------------------------------------
# 2️⃣  Create 1‑D, 2‑D and 3‑D arrays
# -------------------------------------------------
arr_1d = np.array([10, 20, 30, 40])
arr_2d = np.array([[1, 2, 3],
                  [4, 5, 6]])
arr_3d = np.array([[[1, 2],
                    [3, 4]],
                   [[5, 6],
                    [7, 8]]])

print("1D Array shape:", arr_1d.shape)   # (4,)
print("2D Array shape:", arr_2d.shape)   # (2, 3)
print("3D Array shape:", arr_3d.shape)   # (2, 2, 2)

# -------------------------------------------------
# 3️⃣  Broadcasting example
# -------------------------------------------------
# Multiply every element by 5, then add 10 – NumPy does this
# for the whole matrix without a Python loop.
broadcasted_arr = (arr_2d * 5) + 10
print("\nBroadcasted 2D Array:\n", broadcasted_arr)

# -------------------------------------------------
# 4️⃣  Matrix multiplication (dot product)
# -------------------------------------------------
mat_a = np.array([[2, 4],
                  [6, 8]])
mat_b = np.array([[1, 3],
                  [5, 7]])

# Using the @ operator (PEP 465) – same as np.dot(mat_a, mat_b)
mat_product = mat_a @ mat_b
print("\nMatrix multiplication result:\n", mat_product)

# -------------------------------------------------
# 5️⃣  Load a CSV and compute basic stats
# -------------------------------------------------
# 👉 Make sure `data.csv` lives in the same folder as this script,
#    or give an absolute/relative path like 'data/data.csv'.

data = np.genfromtxt('data.csv', delimiter=',', skip_header=1)

# Grab the first two columns (e.g., Hours Studied & Test Score)
col_1 = data[:, 0]      # column 0
col_2 = data[:, 1]      # column 1

print("\nMean (Hours Studied):", np.mean(col_1))
print("Standard Deviation (Hours Studied):", np.std(col_1))
print("Correlation Matrix:\n", np.corrcoef(col_1, col_2))