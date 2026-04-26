from __future__ import annotations


def iter_cv_splits(frame, cv_mode: str, seed: int):
    from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

    if cv_mode == "research_country_year":
        groups = frame["country_year"].astype(str)
        splitter = LeaveOneGroupOut()
        for fold_idx, (train_idx, valid_idx) in enumerate(
            splitter.split(frame, groups=groups)
        ):
            label = groups.iloc[valid_idx[0]]
            yield fold_idx, label, train_idx, valid_idx
        return

    if cv_mode == "group_location":
        groups = frame["location_id"].astype(str)
        splitter = GroupKFold(n_splits=5)
        for fold_idx, (train_idx, valid_idx) in enumerate(
            splitter.split(frame, groups=groups)
        ):
            yield fold_idx, f"fold_{fold_idx + 1}", train_idx, valid_idx
        return

    splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_idx, (train_idx, valid_idx) in enumerate(splitter.split(frame)):
        yield fold_idx, f"fold_{fold_idx + 1}", train_idx, valid_idx
