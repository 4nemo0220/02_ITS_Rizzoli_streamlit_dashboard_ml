@st.cache_resource
def train_model(
    df: pd.DataFrame,
    max_depth: int | None = 4,
    min_samples_leaf: int = 5,
    max_features: str = "sqrt",
):
    X = df[FEATURE_COLS]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        max_depth=max_depth,            # 👉 limita la profondità degli alberi
        min_samples_leaf=min_samples_leaf,  # 👉 richiede più dati per ogni foglia
        max_features=max_features,      # 👉 ogni split vede solo un sottoinsieme di feature
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    majority_class = int(y_test.value_counts().idxmax())
    baseline_preds = [majority_class] * len(y_test)
    baseline_acc = accuracy_score(y_test, baseline_preds)

    metrics = {
        "acc_train": acc_train,
        "acc_test": acc_test,
        "baseline_acc": baseline_acc,
    }

    feature_importances = pd.Series(
        model.feature_importances_,
        index=[FEATURE_LABELS[c] for c in FEATURE_COLS],
    ).sort_values(ascending=True)

    return model, metrics, feature_importances
