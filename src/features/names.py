"""Readable names for the 2,568 numbers in each feature vector."""


def feature_names(n_features):
    """Returns (names, groups). Names look like 'imports[417]'.

    The group is the feature family a number belongs to (header, imports...).
    If the extractor does not expose its structure, generic names are used.
    """
    try:
        from thrember.features import PEFeatureExtractor
        extractor = PEFeatureExtractor()
        names, groups = [], []
        for part in extractor.features:
            for i in range(part.dim):
                names.append(f"{part.name}[{i}]")
                groups.append(part.name)
        if len(names) == n_features:
            return names, groups
    except Exception:
        pass
    return [f"feature_{i}" for i in range(n_features)], ["all"] * n_features
