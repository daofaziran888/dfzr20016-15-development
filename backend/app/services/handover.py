"""改判交接领域服务：已确认改判后把咨询转交新技能组，接手全程保留各方来源。

流转阶段：待接手 → 已接手 → 归档，三阶段占额分别可核对。
- 只有已确认的改判（人工复核已确认且人工判定≠原预测分类）才能启动交接。
- 同一咨询的生效中凭据最多一张，重复提交交接只生效一次。
- 原始预测、原坐席已提交的操作、实际办理人分别保留来源。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService, append_note
from app.store import store

ACTIVE_STATUSES = ("待接手", "已接手")
INQUIRY_OPEN_STATUSES = ("草稿", "待确认")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def find_inquiry(consult_no: str) -> dict[str, Any] | None:
    """按登记编号查咨询登记，凭咨询编号可追溯实际处理结果。"""
    for row in store.rows("inquiry"):
        if row.get("登记编号") == consult_no:
            return row
    return None


def confirmed_rejudgments(consult_no: str) -> list[dict[str, Any]]:
    """该咨询已确认且构成改判（人工判定≠原预测分类）的复核记录，按登记先后排序。"""
    rows = []
    for row in store.rows("human_review"):
        if row.get("status") != "已确认":
            continue
        verdict = str(row.get("人工判定", "")).strip()
        if not verdict or verdict == str(row.get("原预测分类", "")).strip():
            continue
        linked = (
            consult_no in str(row.get("备注说明", ""))
            or consult_no in str(row.get("修正原因", ""))
        )
        if linked:
            rows.append(row)
    return rows


def active_ticket_for(consult_no: str) -> dict[str, Any] | None:
    """该咨询生效中（待接手/已接手）的交接凭据；已归档凭据不再占用。"""
    for row in store.rows("handover"):
        if row.get("咨询编号") == consult_no and row.get("status") in ACTIVE_STATUSES:
            return row
    return None


def agent_quota(agent_name: str) -> tuple[int, int]:
    """在办量按已归属（负责人）且在办（草稿/待确认）的咨询计算；上限来自坐席管理。"""
    limit = 20
    for row in store.rows("agent"):
        if row.get("坐席姓名") == agent_name:
            try:
                limit = int(str(row.get("服务上限") or "20"))
            except (ValueError, TypeError):
                limit = 20
            break
    workload = sum(
        1
        for row in store.rows("inquiry")
        if row.get("负责人") == agent_name and row.get("status") in INQUIRY_OPEN_STATUSES
    )
    return workload, limit


class HandoverService(BaseModuleService):
    MODULE = "handover"
    ENTITY = "交接凭据"
    OPERATION_TERM = "接手办理"
    ACTION_HOLD = None
    LIST_FIELDS = ["咨询编号", "原预测分类", "改判分类", "原坐席", "接手坐席", "登记编号", "负责人", "备注说明"]
    REQUIRED_FIELDS = ["咨询编号", "接手坐席"]
    STATUS_ORDER = ["待接手", "已接手", "归档"]
    ACTION_RULES = {"接手办理": "已接手", "归档凭据": "归档"}
    NEGATIVE_ACTIONS: list[str] = []

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        consult_no = str(values.get("咨询编号", "")).strip()
        inquiry = find_inquiry(consult_no)
        if inquiry is None:
            return None, [f"咨询编号（未找到{consult_no}对应的咨询登记）"]
        # 重复提交交接只生效一次：同一咨询的生效中凭据直接返回，可凭咨询编号查到它。
        existing = active_ticket_for(consult_no)
        if existing is not None:
            append_note(existing, f"重复提交交接未重复生效，仍以{existing.get('登记编号')}为准")
            return existing, []
        # 只有已确认的改判才能启动交接。
        rejudgments = confirmed_rejudgments(consult_no)
        if not rejudgments:
            return None, [f"已确认的改判（{consult_no}尚无已确认改判，不能启动交接）"]
        latest = rejudgments[-1]
        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["咨询编号"] = consult_no
        # 原始预测、原坐席已提交的操作、实际办理人分别保留来源。
        entry["原预测分类"] = entry.get("原预测分类") or latest.get("原预测分类", "")
        confirmed_subject = str(latest.get("人工判定", "")).strip()
        if entry.get("改判分类") and str(entry["改判分类"]).strip() != confirmed_subject:
            append_note(entry, f"登记改判分类{entry['改判分类']}与已确认复核不一致，以复核为准")
        entry["改判分类"] = confirmed_subject
        entry["原坐席"] = entry.get("原坐席") or inquiry.get("负责人", "")
        entry["登记编号"] = entry.get("登记编号") or f"HAND-{entry['id']:04d}"
        entry["status"] = "待接手"
        entry["pending"] = True
        entry["abnormal"] = False
        append_note(entry, self._pending_note(entry, inquiry))
        rows.append(entry)
        return entry, []

    def _pending_note(self, entry: dict[str, Any], inquiry: dict[str, Any] | None) -> str:
        """准确的待接手说明：旧确认在途、名额占满或可接手。"""
        if inquiry and inquiry.get("status") == "待确认":
            return f"待接手：原坐席{entry.get('原坐席')}的确认在途，须等旧确认返回"
        workload, limit = agent_quota(str(entry.get("接手坐席", "")))
        if workload >= limit:
            return f"待接手：{entry.get('接手坐席')}在办名额已满({workload}/{limit})，待释放"
        return f"待接手：{entry.get('接手坐席')}在办{workload}/{limit}，可接手"

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        """重写 run_action：本模块修改在 edit 上下文内，咨询登记的同步放在上下文外。"""
        takeover = None
        with store.edit(self.MODULE):
            entry, msg = self._run_action_core(entry_id, action)
            if entry and action == "接手办理" and entry.get("status") == "已接手":
                takeover = dict(entry)
        if takeover:
            self._sync_inquiry_after_takeover(takeover)
        return entry, msg

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        return self._run_action_core(entry_id, action)

    def _run_action_core(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在或已归档"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不属于{self.MODULE}可执行范围"
        if action == "接手办理":
            return self._take_over(entry)
        previous = entry.get("status")
        entry["status"] = "归档"
        entry["pending"] = False
        append_note(entry, f"凭据自{previous}归档于{_now()}")
        return entry, f"{self.ENTITY}已{action}"

    def _take_over(self, entry: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        if entry.get("status") != "待接手":
            return None, f"凭据当前状态为{entry.get('status')}，不能重复接手"
        consult_no = str(entry.get("咨询编号", ""))
        inquiry = find_inquiry(consult_no)
        if inquiry is None:
            return None, f"咨询{consult_no}不存在或已归档，无法接手"
        # 人工复核可能再次更正主题：凭据上的改判分类过期时需要再分配。
        rejudgments = confirmed_rejudgments(consult_no)
        if rejudgments and str(rejudgments[-1].get("人工判定", "")).strip() != str(entry.get("改判分类", "")).strip():
            newest = rejudgments[-1].get("人工判定")
            entry["abnormal"] = True
            append_note(entry, f"人工复核已更正主题为{newest}，凭据需再分配")
            return None, f"人工复核已更正主题为{newest}，交接凭据需再分配"
        # 旧确认还在途：仍须等旧确认返回，原坐席可继续核对既有确认。
        if inquiry.get("status") == "待确认":
            note = f"原坐席{entry.get('原坐席')}的确认仍在途，须等旧确认返回后接手"
            append_note(entry, f"待接手：{note}")
            return None, note
        # 已占最后一个名额：下一笔咨询仍要获得准确的待接手说明。
        workload, limit = agent_quota(str(entry.get("接手坐席", "")))
        if workload >= limit:
            note = f"{entry.get('接手坐席')}在办名额已满({workload}/{limit})，待释放后接手"
            append_note(entry, f"待接手：{note}")
            return None, note
        entry["status"] = "已接手"
        entry["pending"] = True
        append_note(entry, f"{entry.get('接手坐席')}于{_now()}真正接手，继续办理{consult_no}")
        return entry, f"{self.ENTITY}已由{entry.get('接手坐席')}接手"

    def _sync_inquiry_after_takeover(self, ticket: dict[str, Any]) -> None:
        """商定接手后，把咨询负责人切换为实际办理人，坐席名额关联到实际生效的咨询。"""
        with store.edit("inquiry"):
            inquiry = find_inquiry(str(ticket.get("咨询编号", "")))
            if inquiry is None:
                return
            inquiry["负责人"] = ticket.get("接手坐席", inquiry.get("负责人"))
            append_note(
                inquiry,
                f"交接凭据{ticket.get('登记编号')}已接手：实际办理人{ticket.get('接手坐席')}",
            )

    def stage_snapshot(self) -> dict[str, Any]:
        """待接手、已接手与归档三个流转阶段的占额分别可核对。"""
        stages: dict[str, list[str]] = {status: [] for status in self.STATUS_ORDER}
        for row in store.rows(self.MODULE):
            stages.setdefault(str(row.get("status")), []).append(str(row.get("登记编号", "")))
        return {
            status: {"count": len(refs), "凭据": refs}
            for status, refs in stages.items()
        }
