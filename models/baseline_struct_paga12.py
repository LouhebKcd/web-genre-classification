import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score

FEATS = "outputs/paga12/features_struct.csv"

df = pd.read_csv(FEATS)

# Colonnes à ne pas utiliser comme features
non_feat_cols = {"filepath", "genrename", "genreid", "url", "urlid"}

# On enlève aussi toutes les colonnes qui ressemblent à des identifiants d'URL
urlid_like = [c for c in df.columns if c.lower().startswith("urlid")]

feat_cols = [
    c for c in df.columns
    if c not in non_feat_cols
    and c not in urlid_like
    and pd.api.types.is_numeric_dtype(df[c])
]

X = df[feat_cols]
y = df["genrename"]

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = make_pipeline(
    StandardScaler(with_mean=False),
    LogisticRegression(max_iter=2000, multi_class="ovr", class_weight="balanced")
)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)

print(classification_report(yte, pred, digits=3))
print("F1 macro =", f1_score(yte, pred, average="macro"))
print("Confusion matrix (shape:", confusion_matrix(yte, pred).shape, ")")
