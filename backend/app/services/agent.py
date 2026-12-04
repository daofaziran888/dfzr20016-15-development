"""坐席管理领域服务：管理客服坐席信息，支持技能组分类、在线状态切换、服务上限配置。"""
from __future__ import annotations

from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class AgentService(BaseModuleService):
    MODULE = "agent"
    ENTITY = "坐席信息"
    OPERATION_TERM = "调整坐席"
    ACTION_HOLD = None
    LIST_FIELDS = ["坐席姓名", "技能组", "在线状态", "服务上限", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["坐席姓名", "技能组", "在线状态"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"调整坐席": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    VALID_STATUSES = ["在线", "离线", "忙碌", "休息"]
    VALID_GROUPS = ["技术支持", "售后服务", "售前咨询", "投诉处理", "VIP客户"]

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        online_status = str(values.get("在线状态", ""))
        if online_status not in self.VALID_STATUSES:
            return None, [f"在线状态需为: {', '.join(self.VALID_STATUSES)}"]
        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["服务上限"] = entry.get("服务上限") or "20"
        entry["登记编号"] = entry.get("登记编号") or f"AGEN-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False
        rows.append(entry)
        return entry, []

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "调整坐席":
            entry["status"] = "已确认"
            entry["pending"] = False
            return entry, f"{self.ENTITY}「{entry.get('坐席姓名')}」配置已调整"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def get_available_agents(self, skill_group: str = "") -> list[dict[str, Any]]:
        """获取在线的坐席列表。"""
        agents = [
            row for row in store.rows(self.MODULE)
            if row.get("status") == "已确认" and row.get("在线状态") == "在线"
        ]
        if skill_group:
            agents = [a for a in agents if a.get("技能组") == skill_group]
        return agents

    def assign_to_agent(self, inquiry_id: int, intent_category: str) -> dict[str, Any] | None:
        """根据意图类别和路由规则分配坐席。"""
        from app.services.routing import RoutingService
        router = RoutingService()
        route = router.route_to_agent(intent_category)
        if not route:
            return None
        target_agent_name = route.get("目标坐席", "")
        for agent in self.get_available_agents(intent_category):
            if agent.get("坐席姓名") == target_agent_name:
                return {"agent": agent, "route": route}
        return None

    def get_agent_workload(self) -> dict[str, Any]:
        """在办量按已归属（负责人）且在办（草稿/待确认）的咨询计算。

        返回每个坐席的在办量、服务上限与实际生效的在办咨询编号，
        坐席管理显示的名额由此关联到具体咨询。
        """
        limits: dict[str, str] = {}
        for row in store.rows(self.MODULE):
            name = row.get("坐席姓名", "")
            if name:
                limits[name] = str(row.get("服务上限") or "20")
        workload: dict[str, Any] = {}
        for row in store.rows("inquiry"):
            agent = row.get("负责人", "")
            if not agent or row.get("status") not in ("草稿", "待确认"):
                continue
            bucket = workload.setdefault(agent, {
                "在办量": 0,
                "服务上限": limits.get(agent, "20"),
                "在办咨询": [],
            })
            bucket["在办量"] += 1
            consult_no = row.get("登记编号", "")
            if consult_no:
                bucket["在办咨询"].append(consult_no)
        return workload