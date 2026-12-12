"""Outer domain definitions and nested few-shot sampling."""
import math

import numpy as np
import pandas as pd

from ..data.splits import cancer_proportional_validation
from .domain_audit import counts, fold_id, labels, values


SETTINGS = {"T1-A": "cohort", "T1-B": "cohort", "T2-A": "cancer_type", "T2-B": "cancer_type"}


def assert_disjoint(*partitions):
    seen = set()
    for frame in partitions:
        keys = set(frame.patient_key)
        if seen & keys:
            raise ValueError("Patient appears in more than one transfer partition")
        seen.update(keys)


def make_fold(samples, setting, target, endpoint, model, config):
    axis = SETTINGS[setting]
    clean = samples[samples.eligible_patient]
    held_out = clean[clean[axis].eq(target)]
    if (held_out.empty or target == "unknown"
            or min(counts(held_out).values()) < config["min_target_per_class"]):
        raise ValueError("insufficient eligible target patients per class")
    source = clean[~clean.patient_key.isin(held_out.patient_key)]
    source = source[~source[axis].eq(target)]
    target_cancers = values(held_out, "cancer_type")
    target_cohorts = values(held_out, "cohort")
    target_endpoints = values(held_out, "response_definition")
    if setting == "T1-A":
        source = source[source.cancer_type.isin(target_cancers)]
    if setting == "T2-B":
        source = source[~source.cohort.isin(target_cohorts)]
    if endpoint == "matched":
        if not target_endpoints or set(held_out.response_definition) != target_endpoints:
            raise ValueError("target response definition is missing")
        source = source[source.response_definition.isin(target_endpoints)]
    if min(counts(source).values()) < config["min_source_per_class"]:
        raise ValueError("insufficient source patients per class")
    validation_keys = cancer_proportional_validation(
        source, model["split_seed"], model["validation_fraction"])
    validation = source[source.patient_key.isin(validation_keys)]
    training = source[~source.patient_key.isin(validation_keys)]
    assert_disjoint(training, validation, held_out)
    if any(frame[axis].eq(target).any() for frame in (training, validation)):
        raise ValueError("Held-out domain intersects source")
    if setting == "T2-B" and set(source.cohort) & target_cohorts:
        raise ValueError("Strict source and target share cohorts")

    source_cancers = values(training, "cancer_type")
    source_endpoints = values(training, "response_definition")
    endpoint_status = ("matched" if len(target_endpoints) == 1
                       and set(held_out.response_definition) == set(training.response_definition)
                       else "heterogeneous_or_mismatched" if target_endpoints and source_endpoints else "unknown")
    shared_endpoints = (target_endpoints == source_endpoints
                        and set(held_out.response_definition) == target_endpoints
                        and set(training.response_definition) == source_endpoints)
    if endpoint == "matched" and not shared_endpoints:
        raise ValueError("target endpoint coverage is incomplete in source training")
    info = dict(fold=fold_id(setting, endpoint, target), setting=setting, target=target,
                endpoint_setting=endpoint, endpoint_status=endpoint_status,
                source_endpoints=sorted(source_endpoints), target_endpoints=sorted(target_endpoints),
                seen_cancers=sorted(source_cancers & target_cancers),
                unseen_cancers=sorted(target_cancers - source_cancers),
                shared_cohorts=sorted(values(source, "cohort") & target_cohorts),
                shared_platforms=sorted(values(source, "platform") & values(held_out, "platform")),
                train_patients=training.patient_key.nunique(),
                validation_patients=validation.patient_key.nunique(),
                target_patients=held_out.patient_key.nunique(),
                target_R=counts(held_out)["R"], target_NR=counts(held_out)["NR"])
    parts = pd.concat([training.assign(partition="source_train"),
                       validation.assign(partition="source_validation"),
                       held_out.assign(partition="target_test")], ignore_index=True)
    return parts, info


def few_shot(target, options, seed, mode):
    """Use one stratified query set and nested support prefixes per repetition."""
    rng = np.random.default_rng(seed)
    y = labels(target).sort_index()
    query, remainder = [], {}
    for label in ("R", "NR"):
        keys = rng.permutation(y[y.eq(label)].index)
        n_query = min(len(keys), max(options["min_query_per_class"],
                                     math.ceil(options["query_fraction"] * len(keys))))
        query.extend(keys[:n_query])
        remainder[label] = keys[n_query:]
    natural = rng.permutation(np.concatenate(list(remainder.values())))
    query = target[target.patient_key.isin(query)]
    for k in sorted(set(options["shots"]) | {0}):
        enough = (min(map(len, remainder.values())) >= k if mode == "balanced" else len(natural) >= 2 * k)
        support_keys = (np.concatenate([keys[:k] for keys in remainder.values()])
                        if mode == "balanced" else natural[:2 * k])
        support = target[target.patient_key.isin(support_keys)]
        assert_disjoint(support, query)
        if min(counts(query).values()) < options["min_query_per_class"]:
            yield k, None, query, "too_few_query_patients_per_class"
        elif not enough:
            yield k, None, query, "insufficient_support_patients"
        else:
            yield k, support, query, ""
