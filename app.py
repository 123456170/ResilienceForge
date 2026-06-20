"""
ResilienceForge — Chaos Engineering & DR Validation Agent
No external API key required. All analysis is rule-based / heuristic.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import re
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from enum import Enum

# ── Domain models ────────────────────────────────────────────────────────────

class BlastRadius(str, Enum):
    LOW    = "LOW"      # < 10 % users
    MEDIUM = "MEDIUM"   # 10–50 %
    HIGH   = "HIGH"     # 50–90 %
    CRITICAL = "CRITICAL"  # > 90 %

class RecoveryComplexity(str, Enum):
    SIMPLE   = "SIMPLE"
    MODERATE = "MODERATE"
    COMPLEX  = "COMPLEX"
    EXTREME  = "EXTREME"

class ExperimentTier(str, Enum):
    SAFE = "SAFE"
    MODERATE = "MODERATE"
    BOLD = "BOLD"

@dataclass
class SPOF:
    service: str
    category: str          # DATABASE | QUEUE | CDN | SERVICE | NETWORK
    description: str
    severity: str          # LOW / MEDIUM / HIGH / CRITICAL
    mitigation: str

@dataclass
class ChaosExperiment:
    id: str
    title: str
    target: str
    hypothesis: str
    failure_injection_method: str
    expected_behavior: str
    success_criteria: str
    abort_conditions: str
    blast_radius: BlastRadius
    blast_radius_pct: int
    detection_time_minutes: int
    recovery_complexity: RecoveryComplexity
    tier: ExperimentTier
    prerequisites: List[str] = field(default_factory=list)
    rollback: str = ""

@dataclass
class RunbookIssue:
    step: str
    issue_type: str        # AMBIGUOUS | MISSING_DECISION | UNTESTED | NO_TIME_ESTIMATE
    description: str
    recommendation: str

@dataclass
class RecoveryRisk:
    metric: str            # RTO | RPO
    target_minutes: int
    estimated_minutes: int
    gap_minutes: int
    risk_level: str
    recommendation: str

# ── Analysis engine ──────────────────────────────────────────────────────────

class ResilienceForgeEngine:

    # ── SPOF detection ───────────────────────────────────────────────────────

    SPOF_KEYWORDS = {
        "DATABASE": [
            r"\bsingle.?(db|database|postgres|mysql|mongo|rds)\b",
            r"\bno.?replica\b", r"\bstandalone.?db\b", r"\bmaster.?only\b",
        ],
        "QUEUE": [
            r"\bno.?dlq\b", r"\bwithout.?dead.?letter\b",
            r"\bsingle.?queue\b", r"\bunacked.?messages\b",
        ],
        "CDN": [
            r"\bno.?cdn.?fallback\b", r"\bsingle.?origin\b",
            r"\borigin.?only\b", r"\bno.?cache.?fallback\b",
        ],
        "SERVICE": [
            r"\bno.?redundan\w+\b", r"\bsingle.?instance\b",
            r"\bno.?replica\b", r"\bno.?ha\b", r"\bspof\b",
        ],
        "NETWORK": [
            r"\bsingle.?az\b", r"\bone.?region\b",
            r"\bno.?load.?balanc\w+\b", r"\bno.?failover\b",
        ],
    }

    SEVERITY_MAP = {
        "DATABASE": "CRITICAL",
        "QUEUE":    "HIGH",
        "CDN":      "MEDIUM",
        "SERVICE":  "HIGH",
        "NETWORK":  "CRITICAL",
    }

    MITIGATION_MAP = {
        "DATABASE": "Add read replicas, enable Multi-AZ / synchronous replication, configure automated failover.",
        "QUEUE":    "Configure Dead-Letter Queue (DLQ), set maxReceiveCount, add DLQ CloudWatch alarm.",
        "CDN":      "Add secondary origin group with failover criteria, enable origin shield.",
        "SERVICE":  "Deploy minimum 2 replicas behind a load balancer; use health-check–based routing.",
        "NETWORK":  "Distribute across ≥ 2 Availability Zones; add cross-region failover via Route 53 health checks.",
    }

    def detect_spofs(self, text: str) -> List[SPOF]:
        spofs: List[SPOF] = []
        text_lower = text.lower()
        lines = text.splitlines()

        for category, patterns in self.SPOF_KEYWORDS.items():
            for pattern in patterns:
                for line in lines:
                    if re.search(pattern, line.lower()):
                        service_match = re.search(
                            r"[A-Za-z][\w\-\.]{2,}", line)
                        service = service_match.group(
                            0) if service_match else "Unknown service"
                        spofs.append(SPOF(
                            service=service,
                            category=category,
                            description=line.strip(),
                            severity=self.SEVERITY_MAP[category],
                            mitigation=self.MITIGATION_MAP[category],
                        ))
                        break  # one finding per pattern per category

        # Generic single-instance detector
        for line in lines:
            if re.search(r"\b1\s*(instance|node|pod|replica)\b", line.lower()):
                spofs.append(SPOF(
                    service=line.strip()[:60],
                    category="SERVICE",
                    description=line.strip(),
                    severity="HIGH",
                    mitigation=self.MITIGATION_MAP["SERVICE"],
                ))

        return spofs

    # ── Chaos experiment catalog ──────────────────────────────────────────────

    EXPERIMENT_TEMPLATES = [
        dict(
            id="CE-001",
            title="Database Primary Failure",
            target="Primary database",
            hypothesis="If the primary DB fails, the replica promotes within 60 s and traffic auto-fails over with < 5 s query interruption.",
            failure_injection_method="kill -9 <db_pid> OR RDS failover API: aws rds reboot-db-instance --force-failover",
            expected_behavior="Replica promotion, connection pool reconnect, no data loss.",
            success_criteria="RTO ≤ 60 s; zero committed transactions lost; health check turns green.",
            abort_conditions="Data corruption detected; both primary and replica unreachable > 2 min.",
            blast_radius=BlastRadius.HIGH,
            blast_radius_pct=70,
            detection_time_minutes=2,
            recovery_complexity=RecoveryComplexity.MODERATE,
            tier=ExperimentTier.BOLD,
            prerequisites=["Replica verified lag < 10 s", "Monitoring dashboard open", "Rollback runbook printed"],
            rollback="Repoint connection string to original primary; restart app servers.",
        ),
        dict(
            id="CE-002",
            title="Queue DLQ Overflow",
            target="Message queue / SQS",
            hypothesis="If consumers crash and messages accumulate, DLQ captures all un-processable messages without data loss.",
            failure_injection_method="Stop all consumer processes: systemctl stop consumer; inject poison-pill message via AWS CLI.",
            expected_behavior="Messages routed to DLQ after maxReceiveCount; DLQ alarm fires within 5 min.",
            success_criteria="Zero message loss; DLQ alarm triggers within SLA; consumers restart cleanly.",
            abort_conditions="Messages deleted from queue unexpectedly; DLQ not configured.",
            blast_radius=BlastRadius.MEDIUM,
            blast_radius_pct=30,
            detection_time_minutes=5,
            recovery_complexity=RecoveryComplexity.SIMPLE,
            tier=ExperimentTier.SAFE,
            prerequisites=["DLQ exists and is monitored", "Consumer restart procedure documented"],
            rollback="Restart consumers; replay messages from DLQ.",
        ),
        dict(
            id="CE-003",
            title="Network Partition (AZ failure simulation)",
            target="Availability Zone networking",
            hypothesis="Loss of one AZ shifts all traffic to remaining AZ(s) within 30 s with no user-visible errors.",
            failure_injection_method="tc netem: tc qdisc add dev eth0 root netem loss 100% delay 9999ms; or AWS FIS AvailabilityZone disruption action.",
            expected_behavior="Load balancer health checks fail; traffic drains to healthy AZ; ALB 5xx < 1 %.",
            success_criteria="Failover in ≤ 30 s; error rate < 1 %; latency p99 within 2× baseline.",
            abort_conditions="All AZs impacted; error rate > 10 % for > 2 min.",
            blast_radius=BlastRadius.MEDIUM,
            blast_radius_pct=50,
            detection_time_minutes=1,
            recovery_complexity=RecoveryComplexity.MODERATE,
            tier=ExperimentTier.BOLD,
            prerequisites=["Multi-AZ deployment confirmed", "ALB access logs enabled", "On-call engineer standby"],
            rollback="Remove tc netem rule: tc qdisc del dev eth0 root; verify traffic resumes.",
        ),
        dict(
            id="CE-004",
            title="CDN Origin Failure",
            target="CDN origin server",
            hypothesis="If the CDN origin is unreachable, cached assets are served from edge and fallback origin activates for dynamic requests.",
            failure_injection_method="DNS blackhole: add route 0.0.0.0/0 dev lo in origin host routing table; or block port 443 with iptables.",
            expected_behavior="Static assets served from CDN cache; dynamic requests hit fallback origin; cache-miss 5xx < 2 %.",
            success_criteria="Cache hit ratio ≥ 90 %; fallback origin responds within 3 s; no full outage.",
            abort_conditions="Fallback origin also unreachable; CDN reports 5xx > 10 %.",
            blast_radius=BlastRadius.LOW,
            blast_radius_pct=15,
            detection_time_minutes=3,
            recovery_complexity=RecoveryComplexity.SIMPLE,
            tier=ExperimentTier.SAFE,
            prerequisites=["CDN origin group with fallback configured", "Cache warm-up completed"],
            rollback="Remove iptables rule / restore DNS; verify origin health check.",
        ),
        dict(
            id="CE-005",
            title="Service Memory Exhaustion",
            target="Critical microservice",
            hypothesis="OOM-killed service restarts automatically within 30 s and requests are retried without user impact.",
            failure_injection_method="stress-ng --vm 1 --vm-bytes 95% --timeout 60s OR Chaos Monkey resource pressure.",
            expected_behavior="Container OOM-killed; orchestrator restarts pod; readiness probe delays traffic until healthy.",
            success_criteria="Service restored in ≤ 30 s; retry rate < 5 %; no data corruption.",
            abort_conditions="Restart loop (> 3 restarts in 5 min); downstream cascade failure.",
            blast_radius=BlastRadius.MEDIUM,
            blast_radius_pct=25,
            detection_time_minutes=1,
            recovery_complexity=RecoveryComplexity.SIMPLE,
            tier=ExperimentTier.SAFE,
            prerequisites=["Liveness/readiness probes configured", "Resource limits set on container"],
            rollback="kubectl rollout restart deployment/<service>",
        ),
        dict(
            id="CE-006",
            title="Full Region Failover",
            target="Primary cloud region",
            hypothesis="Total primary region failure triggers DNS-based failover to DR region; RTO meets SLA.",
            failure_injection_method="Route 53 health check forced failure; block all egress from primary VPC via NACL deny-all rule.",
            expected_behavior="Route 53 failover policy activates DR region; DB read replica promoted; S3 cross-region replication intact.",
            success_criteria="RTO ≤ target; RPO ≤ target; core user journeys functional in DR region.",
            abort_conditions="DR region also degraded; data inconsistency detected.",
            blast_radius=BlastRadius.CRITICAL,
            blast_radius_pct=100,
            detection_time_minutes=5,
            recovery_complexity=RecoveryComplexity.EXTREME,
            tier=ExperimentTier.BOLD,
            prerequisites=["DR region warm-standby verified", "Cross-region replication lag < 30 s", "Executive approval", "War room open"],
            rollback="Restore primary region NACLs; re-point Route 53 to primary; demote DR replica.",
        ),
    ]

    def generate_experiments(self, spofs: List[SPOF]) -> List[ChaosExperiment]:
        experiments = []
        for t in self.EXPERIMENT_TEMPLATES:
            experiments.append(ChaosExperiment(**t))
        # Inject SPOF-specific experiments
        for spof in spofs:
            if spof.category == "SERVICE":
                experiments.append(ChaosExperiment(
                    id=f"CE-SPOF-{spof.service[:8].upper()}",
                    title=f"SPOF Kill: {spof.service}",
                    target=spof.service,
                    hypothesis=f"Killing {spof.service} triggers automatic recovery without cascading failures.",
                    failure_injection_method=f"kill -9 $(pgrep -f {spof.service})",
                    expected_behavior="Process supervisor or orchestrator restarts the service.",
                    success_criteria="Service healthy within 60 s; no upstream 5xx spike > 1 %.",
                    abort_conditions="Cascading failures detected in > 2 downstream services.",
                    blast_radius=BlastRadius.HIGH,
                    blast_radius_pct=60,
                    detection_time_minutes=2,
                    recovery_complexity=RecoveryComplexity.MODERATE,
                    tier=ExperimentTier.MODERATE,
                    prerequisites=["Service has process supervisor / k8s deployment"],
                    rollback="systemctl start <service> OR kubectl rollout restart deployment/<service>",
                ))
        return experiments

    # ── Runbook evaluation ────────────────────────────────────────────────────

    RUNBOOK_PATTERNS = [
        (r"\bdo\s+something\b|\bfix\s+it\b|\bcheck\s+things\b", "AMBIGUOUS",
         "Vague action — replace with exact CLI command or UI navigation path."),
        (r"\bif\s+.*\bthen\b(?!.*\belse\b)", "MISSING_DECISION",
         "IF branch has no ELSE / fallback path — add decision tree for both outcomes."),
        (r"\bassume\b|\bshould\s+work\b|\busually\b|\bnormally\b", "UNTESTED",
         "Assumption not validated — add last-tested date and evidence."),
        (r"^(?!.*\d+\s*(min|sec|hour|s\b))", "NO_TIME_ESTIMATE",
         "Step has no time estimate — add expected duration for RTO calculation."),
    ]

    def evaluate_runbook(self, runbook_text: str) -> List[RunbookIssue]:
        issues: List[RunbookIssue] = []
        for i, line in enumerate(runbook_text.splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            for pattern, issue_type, recommendation in self.RUNBOOK_PATTERNS:
                if re.search(pattern, stripped, re.IGNORECASE):
                    issues.append(RunbookIssue(
                        step=f"Line {i}: {stripped[:80]}",
                        issue_type=issue_type,
                        description=f"Pattern detected: '{pattern}'",
                        recommendation=recommendation,
                    ))
        return issues

    # ── RTO / RPO estimation ──────────────────────────────────────────────────

    def estimate_recovery(
        self,
        architecture_text: str,
        rto_target_min: int,
        rpo_target_min: int,
    ) -> List[RecoveryRisk]:
        risks: List[RecoveryRisk] = []
        text_lower = architecture_text.lower()

        # Heuristic RTO estimation
        estimated_rto = 60  # baseline minutes
        if "auto scaling" in text_lower or "autoscaling" in text_lower:
            estimated_rto -= 15
        if "multi-az" in text_lower or "multi az" in text_lower:
            estimated_rto -= 10
        if "active-active" in text_lower:
            estimated_rto -= 20
        if "manual" in text_lower and "failover" in text_lower:
            estimated_rto += 30
        if "single" in text_lower and "region" in text_lower:
            estimated_rto += 45
        estimated_rto = max(5, estimated_rto)

        # Heuristic RPO estimation
        estimated_rpo = 60
        if "synchronous replication" in text_lower:
            estimated_rpo = 0
        elif "async replication" in text_lower or "asynchronous" in text_lower:
            estimated_rpo = 5
        elif "daily backup" in text_lower:
            estimated_rpo = 1440
        elif "hourly backup" in text_lower:
            estimated_rpo = 60
        elif "continuous backup" in text_lower or "pitr" in text_lower:
            estimated_rpo = 1

        for metric, target, estimated in [
            ("RTO", rto_target_min, estimated_rto),
            ("RPO", rpo_target_min, estimated_rpo),
        ]:
            gap = estimated - target
            risk_level = "OK" if gap <= 0 else ("MEDIUM" if gap < 30 else "RECOVERY_RISK")
            risks.append(RecoveryRisk(
                metric=metric,
                target_minutes=target,
                estimated_minutes=estimated,
                gap_minutes=max(0, gap),
                risk_level=risk_level,
                recommendation=(
                    f"✅ {metric} within SLA target."
                    if gap <= 0
                    else f"⚠️ {metric} exceeds target by {gap} min — implement automated failover and reduce manual steps."
                ),
            ))
        return risks

    # ── Game Day schedule ─────────────────────────────────────────────────────

    def build_gameday(self, experiments: List[ChaosExperiment]) -> pd.DataFrame:
        tier_order = {ExperimentTier.SAFE: 1, ExperimentTier.MODERATE: 2, ExperimentTier.BOLD: 3}
        sorted_exp = sorted(experiments, key=lambda e: (tier_order[e.tier], e.blast_radius_pct))
        rows = []
        for slot, exp in enumerate(sorted_exp, 1):
            rows.append({
                "Slot": slot,
                "Tier": exp.tier.value,
                "Experiment": exp.title,
                "Target": exp.target,
                "Blast Radius %": exp.blast_radius_pct,
                "Detection (min)": exp.detection_time_minutes,
                "Recovery": exp.recovery_complexity.value,
                "Prerequisites": " | ".join(exp.prerequisites),
                "Rollback": exp.rollback,
            })
        return pd.DataFrame(rows)


# ── Streamlit UI ─────────────────────────────────────────────────────────────

def severity_badge(s: str) -> str:
    colors = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢", "RECOVERY_RISK": "🔴", "OK": "🟢"}
    return f"{colors.get(s, '⚪')} {s}"

def tier_badge(t: str) -> str:
    m = {"SAFE": "🟢 SAFE", "MODERATE": "🟡 MODERATE", "BOLD": "🔴 BOLD"}
    return m.get(t, t)


def main():
    st.set_page_config(
        page_title="ResilienceForge",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("⚡ ResilienceForge")
    st.caption("Chaos Engineering & Disaster Recovery Validation Agent — no API key required")

    engine = ResilienceForgeEngine()

    # ── Sidebar inputs ────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("📋 Input")
        arch_text = st.text_area(
            "Architecture / Dependency Description",
            height=200,
            placeholder=(
                "e.g. Single RDS instance with no replica. SQS queue with no DLQ. "
                "Single-region deployment. API Gateway → Lambda → RDS (no standby)."
            ),
        )
        runbook_text = st.text_area(
            "DR Runbook (paste steps)",
            height=180,
            placeholder=(
                "Step 1: Check if database is up.\n"
                "Step 2: If primary fails, do something to promote replica.\n"
                "Step 3: Update connection strings (assume this works).\n"
                "Step 4: Notify team."
            ),
        )
        st.subheader("SLA Targets")
        rto_target = st.number_input("RTO Target (minutes)", min_value=1, value=60)
        rpo_target = st.number_input("RPO Target (minutes)", min_value=0, value=15)
        run_btn = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    if not run_btn:
        st.info("👈 Paste your architecture description and DR runbook in the sidebar, then click **Run Analysis**.")

        st.markdown("---")
        st.subheader("🧪 Quick Demo — click Run Analysis with these pre-filled inputs")
        with st.expander("Sample Architecture"):
            st.code(
                "Single RDS Postgres instance with no replica.\n"
                "SQS order-queue has no DLQ configured.\n"
                "CDN points to single origin with no fallback.\n"
                "Auth service runs as 1 instance behind ALB.\n"
                "Entire stack deployed in single AZ us-east-1a.",
                language="text",
            )
        with st.expander("Sample Runbook"):
            st.code(
                "Step 1: Check if the database is responding.\n"
                "Step 2: If it fails, do something to restore service.\n"
                "Step 3: Assume DNS propagation completes.\n"
                "Step 4: Restart application servers.\n"
                "Step 5: Verify the system is healthy.",
                language="text",
            )
        return

    # ── Run analysis ──────────────────────────────────────────────────────────
    with st.spinner("Analyzing architecture for SPOFs…"):
        spofs = engine.detect_spofs(arch_text) if arch_text.strip() else []
        experiments = engine.generate_experiments(spofs)
        runbook_issues = engine.evaluate_runbook(runbook_text) if runbook_text.strip() else []
        recovery_risks = engine.estimate_recovery(arch_text, rto_target, rpo_target)
        gameday_df = engine.build_gameday(experiments)

    # ── KPI strip ─────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SPOFs Found", len(spofs))
    c2.metric("Chaos Experiments", len(experiments))
    c3.metric("Runbook Issues", len(runbook_issues))
    recovery_risk_count = sum(1 for r in recovery_risks if r.risk_level == "RECOVERY_RISK")
    c4.metric("Recovery Risks 🔴", recovery_risk_count)

    st.markdown("---")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 SPOF Analysis",
        "🧪 Chaos Catalog",
        "📋 Runbook Review",
        "⏱️ RTO / RPO",
        "🗓️ Game Day",
    ])

    # Tab 1 — SPOFs
    with tab1:
        st.subheader("Single Points of Failure")
        if not spofs:
            st.success("No obvious SPOFs detected. Consider running a manual architecture review.")
        else:
            spof_df = pd.DataFrame([
                {
                    "Service / Component": s.service,
                    "Category": s.category,
                    "Severity": severity_badge(s.severity),
                    "Description": s.description[:90],
                    "Recommended Mitigation": s.mitigation,
                }
                for s in spofs
            ])
            st.dataframe(spof_df, use_container_width=True, hide_index=True)

            # Severity distribution chart
            severity_counts = pd.Series([s.severity for s in spofs]).value_counts().reset_index()
            severity_counts.columns = ["Severity", "Count"]
            fig = px.pie(
                severity_counts, names="Severity", values="Count",
                color="Severity",
                color_discrete_map={"CRITICAL": "#ef4444", "HIGH": "#f97316", "MEDIUM": "#eab308", "LOW": "#22c55e"},
                title="SPOF Severity Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

    # Tab 2 — Chaos Catalog
    with tab2:
        st.subheader("Chaos Experiment Catalog")
        tier_filter = st.multiselect(
            "Filter by Tier",
            [t.value for t in ExperimentTier],
            default=[t.value for t in ExperimentTier],
        )
        for exp in experiments:
            if exp.tier.value not in tier_filter:
                continue
            with st.expander(f"{tier_badge(exp.tier.value)}  |  {exp.id} — {exp.title}  |  💥 {exp.blast_radius_pct}% users"):
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Blast Radius", f"{exp.blast_radius_pct}%")
                col_b.metric("Detection Time", f"{exp.detection_time_minutes} min")
                col_c.metric("Recovery Complexity", exp.recovery_complexity.value)

                st.markdown(f"**Target:** `{exp.target}`")
                st.markdown(f"**Hypothesis:** {exp.hypothesis}")
                st.markdown(f"**Failure Injection:** `{exp.failure_injection_method}`")
                st.markdown(f"**Expected Behavior:** {exp.expected_behavior}")
                st.markdown(f"**Success Criteria:** {exp.success_criteria}")
                st.markdown(f"**⛔ Abort Conditions:** {exp.abort_conditions}")
                if exp.prerequisites:
                    st.markdown("**Prerequisites:**")
                    for p in exp.prerequisites:
                        st.markdown(f"- {p}")
                if exp.rollback:
                    st.markdown(f"**Rollback:** `{exp.rollback}`")

        # Scatter: blast radius vs detection time
        exp_df = pd.DataFrame([
            {
                "Experiment": e.title,
                "Blast Radius %": e.blast_radius_pct,
                "Detection (min)": e.detection_time_minutes,
                "Complexity": e.recovery_complexity.value,
                "Tier": e.tier.value,
            }
            for e in experiments
        ])
        fig2 = px.scatter(
            exp_df, x="Detection (min)", y="Blast Radius %",
            color="Tier", symbol="Complexity",
            text="Experiment",
            color_discrete_map={"SAFE": "#22c55e", "MODERATE": "#eab308", "BOLD": "#ef4444"},
            title="Blast Radius vs. Detection Time",
            size_max=18,
        )
        fig2.update_traces(textposition="top center", marker_size=12)
        st.plotly_chart(fig2, use_container_width=True)

    # Tab 3 — Runbook Review
    with tab3:
        st.subheader("DR Runbook Evaluation")
        if not runbook_text.strip():
            st.warning("No runbook text provided.")
        elif not runbook_issues:
            st.success("✅ No issues detected in the runbook.")
        else:
            issue_type_icon = {
                "AMBIGUOUS": "🌫️",
                "MISSING_DECISION": "🔀",
                "UNTESTED": "❓",
                "NO_TIME_ESTIMATE": "⏱️",
            }
            for iss in runbook_issues:
                icon = issue_type_icon.get(iss.issue_type, "⚠️")
                with st.expander(f"{icon} {iss.issue_type}  —  {iss.step}"):
                    st.markdown(f"**Issue:** {iss.description}")
                    st.markdown(f"**Recommendation:** {iss.recommendation}")

            # Issue type breakdown
            type_counts = pd.Series([i.issue_type for i in runbook_issues]).value_counts().reset_index()
            type_counts.columns = ["Issue Type", "Count"]
            fig3 = px.bar(type_counts, x="Issue Type", y="Count", color="Issue Type", title="Runbook Issue Breakdown")
            st.plotly_chart(fig3, use_container_width=True)

    # Tab 4 — RTO / RPO
    with tab4:
        st.subheader("RTO / RPO Estimation vs. SLA Targets")
        for risk in recovery_risks:
            badge = severity_badge(risk.risk_level)
            st.markdown(f"### {badge} — {risk.metric}")
            col1, col2, col3 = st.columns(3)
            col1.metric("SLA Target", f"{risk.target_minutes} min")
            col2.metric("Estimated", f"{risk.estimated_minutes} min")
            col3.metric("Gap", f"{risk.gap_minutes} min", delta=-risk.gap_minutes, delta_color="inverse")
            st.info(risk.recommendation)

        # Gauge charts
        for risk in recovery_risks:
            max_val = max(risk.target_minutes, risk.estimated_minutes) * 2
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=risk.estimated_minutes,
                delta={"reference": risk.target_minutes, "increasing": {"color": "red"}, "decreasing": {"color": "green"}},
                gauge={
                    "axis": {"range": [0, max_val]},
                    "bar": {"color": "#3b82f6"},
                    "steps": [
                        {"range": [0, risk.target_minutes], "color": "#dcfce7"},
                        {"range": [risk.target_minutes, max_val], "color": "#fee2e2"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": risk.target_minutes,
                    },
                },
                title={"text": f"{risk.metric} (minutes)"},
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)

    # Tab 5 — Game Day
    with tab5:
        st.subheader("🗓️ Game Day Schedule")
        st.markdown(
            "Experiments are ordered **SAFE → MODERATE → BOLD**. "
            "Complete each tier before advancing to the next."
        )

        tier_colors = {"SAFE": "🟢", "MODERATE": "🟡", "BOLD": "🔴"}
        for tier in ["SAFE", "MODERATE", "BOLD"]:
            subset = gameday_df[gameday_df["Tier"] == tier]
            if subset.empty:
                continue
            st.markdown(f"#### {tier_colors[tier]} {tier} Tier")
            st.dataframe(
                subset[["Slot", "Experiment", "Target", "Blast Radius %", "Detection (min)", "Recovery", "Rollback"]],
                use_container_width=True,
                hide_index=True,
            )

        # Download Game Day as CSV
        csv = gameday_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Game Day Schedule (CSV)",
            data=csv,
            file_name="resilienceforge_gameday.csv",
            mime="text/csv",
        )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        "ResilienceForge — Built with Streamlit · All analysis is heuristic and rule-based · "
        "Validate findings with your platform and security teams before executing experiments in production."
    )


if __name__ == "__main__":
    main()
