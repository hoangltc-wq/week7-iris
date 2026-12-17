import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("data/iris.csv")
X, y = df.iloc[:, :4].to_numpy(), df["nhan"].to_numpy()
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

models = {
    "k-NN (k=5)": KNeighborsClassifier(5),
    "MLP (16,8)": make_pipeline(StandardScaler(),
        MLPClassifier((16, 8), max_iter=2000, random_state=0)),
}
for name, m in models.items():
    pred = m.fit(X_tr, y_tr).predict(X_te)
    cv = cross_val_score(m, X, y, cv=5)
    print(f"{name}: test={accuracy_score(y_te, pred):.3f} "
          f"cv={cv.mean():.3f} +/- {cv.std():.3f}")
    print(confusion_matrix(y_te, pred))
