import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def normalize_id(value):
    """統一訂單編號格式，避免 123 和 123.0 無法配對。"""

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value if value else None


def normalize_id_list(values):
    """將訂單 ID 整理成一致的字串清單。"""

    if values is None:
        return []

    if not isinstance(values, (list, tuple, set)):
        values = [values]

    result = []

    for value in values:
        value = normalize_id(value)

        if value is not None:
            result.append(value)

    return result


def match_orders(alert, orders_df):

    orders = orders_df.copy()

    # 建立統一格式的比對欄位
    orders["_order_id_key"] = (
        orders["order_id"].map(normalize_id)
    )

    orders["_item_id_key"] = (
        orders["order_item_id"].map(normalize_id)
    )

    orders["_supplier_key"] = (
        orders["supplier_id"].map(normalize_id)
    )

    orders["_sku_key"] = (
        orders["sku"].map(normalize_id)
    )

    orders["_order_date"] = pd.to_datetime(
        orders["order_date"], errors="coerce"
    )

    orders["_shipping_date"] = pd.to_datetime(
        orders["shipping_date"], errors="coerce"
    )

    # 取得警報資訊
    alert_id = alert.get("alert_id")
    scope_type = alert.get("scope_type")

    if not bool(alert.get("in_scope", True)):
        return {
            "matches": pd.DataFrame(),
            "review_reason": "out_of_scope"
        }

    if bool(alert.get("parse_error", False)):
        return {
            "matches": pd.DataFrame(),
            "review_reason": "parse_error"
        }

    events = alert.get("events")

    if not isinstance(events, list) or len(events) == 0:
        return {
            "matches": pd.DataFrame(),
            "review_reason": "missing_events"
        }

    target_order_ids = normalize_id_list(
        alert.get("target_order_ids")
    )

    target_item_ids = normalize_id_list(
        alert.get("target_order_item_ids")
    )

    incident_time = pd.to_datetime(
        alert.get("incident_timestamp"),
        errors="coerce"
    )

    results = []
    review_reasons = []

    # 逐一處理每個事件
    for event_index, event in enumerate(events):

        if not isinstance(event, dict):
            review_reasons.append("invalid_event")
            continue

        supplier = normalize_id(
            event.get("supplier_id")
        )

        skus = normalize_id_list(
            event.get("affected_skus")
        )

        candidates = orders.copy()
        match_basis = None

        # --------------------------------
        # A. explicit_orders
        # --------------------------------

        if scope_type == "explicit_orders":

            if target_item_ids:

                candidates = candidates[
                    candidates["_item_id_key"].isin(
                        target_item_ids
                    )
                ]

                match_basis = "order_item_id"

            elif target_order_ids:

                candidates = candidates[
                    candidates["_order_id_key"].isin(
                        target_order_ids
                    )
                ]

                match_basis = "order_id"

                if not skus:
                    review_reasons.append(
                        "human_review_missing_sku"
                    )
                    continue

            else:
                review_reasons.append(
                    "human_review_missing_target_id"
                )
                continue

            # 有提供供應商就進一步篩選
            if supplier is not None:
                candidates = candidates[
                    candidates["_supplier_key"] == supplier
                ]

            elif not target_item_ids:
                review_reasons.append(
                    "human_review_missing_supplier"
                )
                continue

            # 有提供 SKU 就進一步篩選
            if skus:
                candidates = candidates[
                    candidates["_sku_key"].isin(skus)
                ]

        # --------------------------------
        # B. supplier_sku
        # --------------------------------

        elif scope_type == "supplier_sku":

            if supplier is None:
                review_reasons.append(
                    "human_review_missing_supplier"
                )
                continue

            if not skus:
                review_reasons.append(
                    "human_review_missing_sku"
                )
                continue

            if pd.isna(incident_time):
                review_reasons.append(
                    "human_review_missing_timestamp"
                )
                continue

            candidates = candidates[
                (candidates["_supplier_key"] == supplier)
                & (candidates["_sku_key"].isin(skus))
                & (candidates["_order_date"] <= incident_time)
                & (incident_time < candidates["_shipping_date"])
            ]

            match_basis = "supplier_sku_time"

        else:
            review_reasons.append(
                "unsupported_scope_type"
            )
            continue

        # --------------------------------
        # C. 保存配對結果
        # --------------------------------

        if candidates.empty:
            review_reasons.append("no_matching_orders")
            continue

        candidates = candidates.copy()

        candidates["alert_id"] = alert_id
        candidates["event_index"] = event_index
        candidates["incident_timestamp"] = incident_time
        candidates["delay_days"] = event.get("delay_days")
        candidates["capacity_drop_pct"] = event.get(
            "capacity_drop_pct"
        )
        candidates["match_basis"] = match_basis

        results.append(candidates)

    # --------------------------------
    # D. 合併所有事件的配對結果
    # --------------------------------

    if results:
        matched_orders = pd.concat(
            results,
            ignore_index=True
        )

        # 同一警報內若同一訂單明細被多個事件配對，
        # 先標記人工覆核，不直接重複計算成本。
        duplicate_mask = matched_orders.duplicated(
            subset=["order_item_id"],
            keep=False
        )

        if duplicate_mask.any():
            review_reasons.append(
                "human_review_duplicate_order_item"
            )

    else:
        matched_orders = pd.DataFrame()

    # --------------------------------
    # E. 決定配對狀態
    # --------------------------------

    if review_reasons:
        review_reason = "|".join(
            sorted(set(review_reasons))
        )

    elif not matched_orders.empty:
        review_reason = "matched"

    else:
        review_reason = "no_matching_orders"

    return {
        "matches": matched_orders,
        "review_reason": review_reason
    }


def calculate_costs(matches, cost_config):

    result = matches.copy()

    # 取得成本參數
    delay_rate = cost_config["delay_penalty_rate_per_day"]
    expedite_unit_cost = cost_config["expedite_cost_per_unit"]
    expedite_days_saved = cost_config["expedite_days_saved"]

    # 將數值轉換成數字
    qty = pd.to_numeric(result["qty"], errors="coerce")
    order_value = pd.to_numeric(
        result["order_value"], errors="coerce"
    )
    delay_days = pd.to_numeric(
        result["delay_days"], errors="coerce"
    )

    # 檢查必要資訊是否完整
    valid = (
        qty.notna()
        & order_value.notna()
        & delay_days.notna()
        & (qty > 0)
        & (order_value >= 0)
        & (delay_days >= 0)
    )

    # 預設成本為空值
    result["keep_cost"] = float("nan")
    result["expedite_cost"] = float("nan")

    # 計算 Keep 成本
    result.loc[valid, "keep_cost"] = (
        order_value[valid]
        * delay_rate
        * delay_days[valid]
    )

    # 計算 Expedite 成本
    remaining_delay = (
        delay_days - expedite_days_saved
    ).clip(lower=0)

    result.loc[valid, "expedite_cost"] = (
        qty[valid] * expedite_unit_cost
        + order_value[valid]
        * delay_rate
        * remaining_delay[valid]
    )

    # 標記成本狀態
    result["cost_status"] = "missing_information"
    result.loc[valid, "cost_status"] = "ready"

    return result


def decide_alert(
    cost_df,
    cost_config,
    match_review_reason="matched",
    strategy="optimize"
):

    result = cost_df.copy()

    # 檢查決策策略
    if strategy not in ["optimize", "no_reaction"]:
        raise ValueError("Unknown strategy")

    # =================================
    # Step 1: 配對階段人工覆核
    # =================================

    if match_review_reason != "matched":
        return {
            "decision": "human_review",
            "review_reason": match_review_reason,
            "details": result
        }

    # =================================
    # Step 2: 檢查是否有配對資料
    # =================================

    if result.empty:
        return {
            "decision": "human_review",
            "review_reason": "no_matching_orders",
            "details": result
        }

    # =================================
    # Step 3: 檢查重複訂單明細
    # =================================

    if result["order_item_id"].duplicated().any():
        return {
            "decision": "human_review",
            "review_reason": "duplicate_order_item",
            "details": result
        }

    # =================================
    # Step 4: 計算兩種方案的總成本
    # =================================

    keep_total = result["keep_cost"].sum()
    expedite_total = result["expedite_cost"].sum()

    # =================================
    # Strategy 1: no_reaction
    # =================================

    if strategy == "no_reaction":

        result["decision"] = "Keep"
        result["selected_cost"] = result["keep_cost"]

        return {
            "decision": "Keep",
            "keep_total": keep_total,
            "expedite_total": expedite_total,
            "selected_cost": keep_total,
            "review_reason": "no_reaction_strategy",
            "details": result
        }

    # =================================
    # Strategy 2: optimize
    # =================================

    # 檢查成本資訊是否完整
    if (result["cost_status"] != "ready").any():

        result["decision"] = "human_review"
        result["selected_cost"] = float("nan")

        return {
            "decision": "human_review",
            "keep_total": keep_total,
            "expedite_total": expedite_total,
            "selected_cost": None,
            "review_reason": "missing_cost_information",
            "details": result
        }

    # 比較整則警報的最低成本
    minimum_cost = min(keep_total, expedite_total)

    threshold = cost_config[
        "human_review_cost_threshold"
    ]

    # =================================
    # Step 5: 判斷最終決策
    # =================================

    if minimum_cost >= threshold:

        decision = "human_review"

    elif keep_total <= expedite_total:

        decision = "Keep"

    else:

        decision = "Expedite"

    result["decision"] = decision

    if decision == "Keep":

        result["selected_cost"] = result["keep_cost"]

    elif decision == "Expedite":

        result["selected_cost"] = result["expedite_cost"]

    else:

        result["selected_cost"] = float("nan")

    selected_cost = (
        minimum_cost if decision != "human_review"
        else None
    )

    return {
        "decision": decision,
        "keep_total": keep_total,
        "expedite_total": expedite_total,
        "minimum_cost": minimum_cost,
        "selected_cost": selected_cost,
        "review_reason": (
            "cost_threshold_exceeded"
            if decision == "human_review"
            else "automatic_decision"
        ),
        "details": result
    }


def decide(
    result,
    orders_df,
    cost_config,
    strategy="optimize",
    incident_timestamp=None,
    scope_type=None,
    target_order_ids=None,
    target_order_item_ids=None,
):
    """
    整合訂單配對、成本計算及整則警報決策。
    Out-of-scope 警報直接排除，不進行成本計算。
    """

    # 1. 將 ExtractionResult 轉成 dict
    if hasattr(result, "model_dump"):
        alert = result.model_dump()

    elif hasattr(result, "dict"):
        alert = result.dict()

    elif isinstance(result, pd.Series):
        alert = result.to_dict()

    elif isinstance(result, dict):
        alert = result.copy()

    else:
        raise TypeError("Unsupported result type")

    # 2. 將 Event 物件轉成 dict
    events = alert.get("events", [])

    alert["events"] = [
        event.model_dump()
        if hasattr(event, "model_dump")
        else event.dict()
        if hasattr(event, "dict")
        else event
        for event in events
    ]

    # 3. 加入事件中繼資料
    if incident_timestamp is not None:
        alert["incident_timestamp"] = incident_timestamp

    if scope_type is not None:
        alert["scope_type"] = scope_type

    elif not alert.get("scope_type"):
        alert["scope_type"] = "supplier_sku"

    if target_order_ids is not None:
        alert["target_order_ids"] = target_order_ids

    if target_order_item_ids is not None:
        alert["target_order_item_ids"] = target_order_item_ids

    # =================================
    # 4. Out-of-scope 直接排除
    # =================================

    in_scope = alert.get("in_scope", True)

    if in_scope is not None and pd.notna(in_scope) and not bool(in_scope):

        return {
            "alert_id": alert.get("alert_id"),
            "decision": "out_of_scope",
            "review_reason": "out_of_scope",
            "human_review_required": False,
            "matched_order_items": 0,
            "match_review_reason": "out_of_scope",
            "keep_total": None,
            "expedite_total": None,
            "selected_cost": None,
            "details": pd.DataFrame()
        }

    # =================================
    # 5. 訂單配對
    # =================================

    match_result = match_orders(
        alert,
        orders_df
    )

    matches = match_result["matches"]

    # =================================
    # 6. 計算成本
    # =================================

    if matches.empty:
        cost_df = matches

    else:
        cost_df = calculate_costs(
            matches,
            cost_config
        )

    # =================================
    # 7. 整則警報決策
    # =================================

    decision_result = decide_alert(
        cost_df,
        cost_config,
        match_review_reason=match_result["review_reason"],
        strategy=strategy
    )

    # =================================
    # 8. 整理輸出
    # =================================

    decision_result["alert_id"] = alert.get("alert_id")

    decision_result["matched_order_items"] = len(matches)

    decision_result["match_review_reason"] = (
        match_result["review_reason"]
    )

    return decision_result

