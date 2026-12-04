"""咨询登记领域服务：受理客服咨询，自动触发意图预测，启动全链路处理。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService, append_note
from app.store import store


class InquiryService(BaseModuleService):
    MODULE = "inquiry"
    ENTITY = "咨询记录"
    OPERATION_TERM = "登记咨询"
    ACTION_HOLD = None
    LIST_FIELDS = ["用户编号", "咨询内容", "咨询渠道", "登记时间", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["用户编号", "咨询内容", "咨询渠道"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"登记咨询": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        """重写 create_entry，将登记动作放在 edit 上下文内，将跨模块预测放在上下文外。"""
        with store.edit(self.MODULE):
            entry, missing = self._create_entry_core(values)
        if entry and not missing:
            self._auto_predict(entry)
        return entry, missing

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        return self._create_entry_core(values)

    def _create_entry_core(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["登记时间"] = entry.get("登记时间") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        entry["登记编号"] = entry.get("登记编号") or f"INQU-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False
        rows.append(entry)
        return entry, []

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在或已归档"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不属于{self.MODULE}可执行范围"
        if action == "提交确认":
            return self._submit_confirm(entry)
        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def _submit_confirm(self, entry: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """提交确认：存在改判交接凭据时核对办理资格。

        同一条咨询最多有一个有权继续提交确认的坐席：凭据待接手时只有原坐席
        的在途确认可继续核对，凭据已接手后确认权归接手坐席。
        """
        from app.services.handover import active_ticket_for, confirmed_rejudgments
        consult_no = str(entry.get("登记编号", ""))
        ticket = active_ticket_for(consult_no)
        if ticket is None:
            entry["status"] = "待确认"
            entry["pending"] = True
            return entry, f"{self.ENTITY}已提交确认"
        if ticket.get("status") == "已接手":
            handler = ticket.get("接手坐席", "")
            entry["status"] = "待确认"
            entry["pending"] = True
            note = f"交接凭据{ticket.get('登记编号')}已接手：{handler}继续办理，确认在途"
            append_note(entry, note)
            return entry, note
        # 凭据待接手：人工复核可能已再次更正主题，凭据需再分配。
        rejudgments = confirmed_rejudgments(consult_no)
        if rejudgments and str(rejudgments[-1].get("人工判定", "")).strip() != str(ticket.get("改判分类", "")).strip():
            note = f"人工复核已更正主题为{rejudgments[-1].get('人工判定')}，交接凭据{ticket.get('登记编号')}需再分配"
            append_note(entry, note)
            return None, note
        if entry.get("status") == "待确认":
            note = (
                f"交接凭据{ticket.get('登记编号')}待接手：原坐席{ticket.get('原坐席')}的确认在途，"
                f"可继续核对既有确认；{ticket.get('接手坐席')}须等旧确认返回后接手"
            )
            append_note(entry, note)
            return entry, note
        note = f"交接凭据{ticket.get('登记编号')}待接手，须由{ticket.get('接手坐席')}先完成接手"
        append_note(entry, note)
        return None, note

    def _auto_predict(self, inquiry: dict[str, Any]) -> None:
        """登记咨询后自动进行意图预测。在 edit 上下文外调用，可以安全修改其他模块。"""
        from app.services.intent_predict import IntentPredictService
        text = inquiry.get("咨询内容", "")
        if not text:
            return
        predictor = IntentPredictService()
        result = predictor.predict_intent(text)
        pred_text = result.get("预测分类", "未分类")
        pred_score = result.get("置信度分数", 0)
        needs_review = result.get("需人工复核", False)

        # 创建意图预测记录
        with store.edit("intent_predict"):
            pred_rows = store.rows("intent_predict")
            pred_id = max((int(row.get("id", 0)) for row in pred_rows), default=0) + 1
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            pred_rows.append({
                "id": pred_id,
                "原始咨询": text,
                "预测分类": str(pred_text),
                "置信度分数": str(pred_score),
                "预测时间": now,
                "登记编号": f"INTE-{pred_id:04d}",
                "负责人": inquiry.get("负责人", ""),
                "生效版本": "v1.0",
                "备注说明": f"自动触发预测 咨询INQU-{inquiry['id']:04d}"
                + (" | 需人工复核" if needs_review else ""),
                "status": "草稿",
                "pending": True,
                "abnormal": needs_review,
            })

        # 低置信度自动创建人工复核记录
        if needs_review:
            with store.edit("human_review"):
                review_rows = store.rows("human_review")
                rev_id = max((int(row.get("id", 0)) for row in review_rows), default=0) + 1
                review_rows.append({
                    "id": rev_id,
                    "原预测分类": str(pred_text),
                    "人工判定": "",
                    "修正原因": "低置信度自动转复核",
                    "复核人": "",
                    "登记编号": f"HUMA-{rev_id:04d}",
                    "负责人": inquiry.get("负责人", ""),
                    "生效版本": "v1.0",
                    "备注说明": f"咨询INQU-{inquiry['id']:04d}预测置信度不足，需人工复核",
                    "status": "草稿",
                    "pending": True,
                    "abnormal": False,
                })