# ==========================
# 0. Import thư viện
# ==========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re, string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

from wordcloud import WordCloud

# ==========================
# 1. Đọc dữ liệu & Khám phá
# ==========================
df_fake = pd.read_csv("btl nhập môn/archive/Fake.csv")
df_true = pd.read_csv("btl nhập môn/archive/True.csv")

df_fake["label"] = 0   # 0 = Fake
df_true["label"] = 1   # 1 = True
df = pd.concat([df_fake, df_true], axis=0).reset_index(drop=True)

print(">>> Cấu trúc dữ liệu:")
print(df.info())
print("\n>>> Một vài dòng dữ liệu:")
print(df.head())

# Độ dài văn bản
df["text_length"] = df["text"].apply(lambda x: len(str(x).split()))

# ==========================
# 1a. Trực quan hóa EDA
# ==========================
plt.figure(figsize=(14,6))

plt.subplot(1,2,1)
sns.countplot(x="label", data=df, palette="Set2")
plt.xticks([0,1], ["Fake", "True"])
plt.title("Phân phối nhãn (Fake vs True)")

plt.subplot(1,2,2)
sns.histplot(df["text_length"], bins=50, kde=True, color="purple")
plt.title("Phân phối độ dài văn bản (số từ)")

plt.tight_layout()
plt.show()

# ==========================
# 2. Tiền xử lý văn bản
# ==========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)  
    text = text.translate(str.maketrans("", "", string.punctuation))  
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

print("\n>>> Ví dụ trước & sau xử lý:")
print("Trước:", df["text"].iloc[0][:200])
print("Sau:", df["clean_text"].iloc[0][:200])

# ==========================
# 3. Vector hóa văn bản (TF-IDF)
# ==========================
X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf_vectorizer = TfidfVectorizer(max_features=3000)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print("\nKích thước TF-IDF:", X_train_tfidf.shape)

# ==========================
# 3a. PCA trực quan dữ liệu
# ==========================
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_train_tfidf.toarray()[:1000])  
y_sample = y_train.iloc[:1000]

plt.figure(figsize=(6,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=y_sample,
                palette=["red","green"], alpha=0.7)
plt.title("Phân bố dữ liệu sau TF-IDF (PCA 2D)")
plt.show()

# ==========================
# 4. Huấn luyện 3 mô hình
# ==========================
models = {
    "Naive Bayes": MultinomialNB(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=50, random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append([name, acc, prec, rec, f1])
    
    print(f"\n>>> {name}")
    print(classification_report(y_test, y_pred, target_names=["Fake", "True"]))

# ==========================
# 5. Đánh giá & Trực quan
# ==========================
df_results = pd.DataFrame(results, columns=["Mô hình","Accuracy","Precision","Recall","F1-score"])
print("\nBảng so sánh mô hình:\n", df_results)

df_results.set_index("Mô hình").plot(kind="bar", figsize=(10,6))
plt.title("So sánh hiệu suất 3 mô hình")
plt.ylabel("Điểm số")
plt.xticks(rotation=0)
plt.ylim(0,1)
plt.show()

# Ma trận nhầm lẫn của Decision Tree (ví dụ chọn mô hình này để minh họa)
best_model = DecisionTreeClassifier(max_depth=50, random_state=42)
best_model.fit(X_train_tfidf, y_train)
y_pred = best_model.predict(X_test_tfidf)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fake", "True"], yticklabels=["Fake", "True"])
plt.title("Ma trận nhầm lẫn - Decision Tree")
plt.xlabel("Dự đoán")
plt.ylabel("Thực tế")
plt.show()

# ==========================
# 6. Wordcloud trực quan
# ==========================
plt.figure(figsize=(14,6))

plt.subplot(1,2,1)
fake_texts = " ".join(df[df["label"]==0]["clean_text"])
wordcloud_fake = WordCloud(width=800, height=400, background_color="white").generate(fake_texts)
plt.imshow(wordcloud_fake, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud - Tin Giả")

plt.subplot(1,2,2)
true_texts = " ".join(df[df["label"]==1]["clean_text"])
wordcloud_true = WordCloud(width=800, height=400, background_color="white").generate(true_texts)
plt.imshow(wordcloud_true, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud - Tin Thật")

plt.show()

# ==========================
# 7. Hàm dự đoán tin mới
# ==========================
def du_doan_tin_tuc(van_ban):
    vb_clean = clean_text(van_ban)
    vb_vec = tfidf_vectorizer.transform([vb_clean])
    du_doan = best_model.predict(vb_vec)[0]
    if du_doan == 0:
        return "❌ Tin giả"
    else:
        return "✅ Tin thật"

print("\n===== KẾT QUẢ DỰ ĐOÁN TRÊN TẬP TEST =====")
ket_qua = pd.DataFrame({
    "Van_ban": X_test.sample(5, random_state=42),
})
ket_qua["Du_doan"] = ket_qua["Van_ban"].apply(du_doan_tin_tuc)

for i, row in ket_qua.iterrows():
    print("\n---")
    print("Văn bản:", row["Van_ban"][:200], "...")
    print("Kết quả:", row["Du_doan"])
