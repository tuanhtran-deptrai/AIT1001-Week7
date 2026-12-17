import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# 1. Doc du lieu Iris
df = pd.read_csv("data/iris.csv")
X = df.iloc[:, :4].to_numpy()
y = df["nhan"].to_numpy()

# 2. Chia du lieu: 70% train, 30% test
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Chuan hoa du lieu
sc = StandardScaler().fit(X_tr)
X_tr = sc.transform(X_tr)
X_te = sc.transform(X_te)

# 4. Mo hinh k-NN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_tr, y_tr)
acc_knn = knn.score(X_te, y_te)

# 5. Mo hinh MLP
mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    max_iter=2000,
    random_state=0
)
mlp.fit(X_tr, y_tr)
acc_mlp = mlp.score(X_te, y_te)

# 6. In ket qua
print("So mau huan luyen:", len(X_tr))
print("So mau kiem tra:", len(X_te))
print(f"k-NN Accuracy: {acc_knn:.4f} ({acc_knn*100:.2f}%)")
print(f"MLP Accuracy: {acc_mlp:.4f} ({acc_mlp*100:.2f}%)")