"""Platform assembly: wires settings, broker adapter, ledger and agents
into a runnable system. This is the single composition root used by the
CLI, the API server and the tests."""

from __future__ import annotations

from dataclasses import dataclass

from .audit.selfaudit import SelfAuditAgent
from .broker.base import BrokerAdapter
from .broker.discovery import DiscoveryAgent
from .broker.sim_adapter import SimBrokerAdapter, SimConfig
from .core.clock import Clock
from .core.config import ProfileConfig, Settings, load_profile
from .core.errors import BrokerUnavailableError, LiveInterlockError
from .core.logging import get_logger
from .core.modes import Mode
from .database.ledger import Ledger, LedgerReliability
from .debate.consensus import ConsensusEngine
from .events.calendar import EconomicEventAgent, FileCalendarProvider
from .execution.agent import ExecutionAgent
from .orchestrator.chief import ChiefOrchestrator
from .orchestrator.pipeline import SymbolPipeline
from .portfolio.exposure import ExposureAgent
from .reporting.attribution import AttributionAgent
from .risk.authority import RiskAuthority
from .risk.limits import RiskLimits
from .sessions.intel import SessionIntelligenceAgent
from .strategies.registry import build_swarm, entry_strategies
from .supervisor.supreme import SupremeTradeSupervisor

log = get_logger(__name__)


@dataclass
class Platform:
    settings: Settings
    profile: ProfileConfig
    ledger: Ledger
    adapter: BrokerAdapter
    discovery: DiscoveryAgent
    orchestrator: ChiefOrchestrator
    risk: RiskAuthority
    execution: ExecutionAgent
    attribution: AttributionAgent
    audit: SelfAuditAgent
    calendar: EconomicEventAgent
    clock: Clock


def _database_path(url: str) -> str:
    if url.startswith("sqlite:///"):
        return url[len("sqlite:///"):]
    if url.startswith("sqlite://"):
        return url[len("sqlite://"):]
    # Non-sqlite URLs: the ledger runs on its sqlite file locally; production
    # Postgres deployment is documented in docs/OPERATIONS.md.
    log.warning("non-sqlite AEGIS_DATABASE_URL; using local aegis.db for the ledger")
    return "aegis.db"


def build_adapter(settings: Settings) -> BrokerAdapter:
    """MT5 when configured and importable; otherwise the simulator (with a
    loud, honest log line — the simulator never masquerades as a broker)."""
    if settings.mode in (Mode.DEMO, Mode.LIVE) or settings.mt5_terminal_path or settings.mt5_login:
        try:
            from .broker.mt5_adapter import MT5Adapter
            adapter = MT5Adapter(
                terminal_path=settings.mt5_terminal_path,
                login=settings.mt5_login,
                password=settings.mt5_password,
                server=settings.mt5_server,
            )
            status = adapter.connect()
            if status.connected:
                return adapter
            raise BrokerUnavailableError(status.detail)
        except BrokerUnavailableError as exc:
            if settings.mode in (Mode.DEMO, Mode.LIVE):
                raise      # never silently simulate when real execution was requested
            log.warning("MT5 unavailable (%s); falling back to simulator for %s mode",
                        exc, settings.mode.value)
    sim = SimBrokerAdapter(SimConfig())
    sim.connect()
    return sim


def build_platform(settings: Settings | None = None, ledger: Ledger | None = None,
                   adapter: BrokerAdapter | None = None, clock: Clock | None = None) -> Platform:
    settings = settings or Settings()
    settings.assert_profile_allowed()
    if settings.mode == Mode.LIVE:
        settings.assert_live_allowed()

    clock = clock or Clock()
    profile = load_profile(settings.profile)
    ledger = ledger or Ledger(_database_path(settings.database_url))
    ledger.record_config(clock.ts(), settings.masked())

    adapter = adapter or build_adapter(settings)
    discovery = DiscoveryAgent(adapter, settings.mt5_investor_password, clock=clock)
    result = discovery.discover(profile.symbols)
    if settings.mode in (Mode.DEMO, Mode.LIVE) and not result.execution_permitted:
        raise LiveInterlockError("execution not permitted: " + "; ".join(result.warnings))
    if settings.mode == Mode.LIVE and result.is_demo:
        log.warning("LIVE mode configured but the connected account is a DEMO account")
    if settings.mode == Mode.DEMO and result.is_demo is False:
        raise LiveInterlockError("DEMO mode configured but a LIVE account is connected — refusing")

    limits = RiskLimits.from_profile(profile)
    risk = RiskAuthority(limits, clock=clock)
    execution = ExecutionAgent(adapter, ledger, clock=clock)
    exposure = ExposureAgent(clock=clock)
    sessions = SessionIntelligenceAgent(clock=clock)
    calendar = EconomicEventAgent(
        provider=FileCalendarProvider(settings.calendar_file) if settings.calendar_provider == "file" else None,
        block_before_s=profile.block_minutes_before_high_impact * 60,
        block_after_s=profile.block_minutes_after_high_impact * 60,
        clock=clock,
    )
    calendar.refresh(clock.ts())

    swarm = build_swarm(profile.strategies, clock=clock)
    strategies = entry_strategies(swarm)
    consensus_engine = ConsensusEngine(reliability=LedgerReliability(ledger), clock=clock)
    supervisor = SupremeTradeSupervisor(profile.min_confidence, profile.max_uncertainty, clock=clock)

    pipelines: dict[str, SymbolPipeline] = {}
    exec_tf = "M5" if "M5" in profile.timeframes else profile.timeframes[0]
    ctx_tf = "H1" if "H1" in profile.timeframes else profile.timeframes[-1]
    for symbol, spec in result.resolved.items():
        pipelines[symbol] = SymbolPipeline(
            symbol=symbol, spec=spec, timeframes=profile.timeframes,
            strategies=strategies, consensus=consensus_engine, supervisor=supervisor,
            risk=risk, sessions=sessions, calendar=calendar, clock=clock,
            execution_tf=exec_tf, context_tf=ctx_tf,
        )

    orchestrator = ChiefOrchestrator(
        mode=settings.mode, adapter=adapter, pipelines=pipelines, risk=risk,
        execution=execution, exposure=exposure, ledger=ledger,
        evaluation_interval_s=profile.evaluation_interval_seconds, clock=clock,
        # No market data source exists on the simulator; enable the clearly
        # labeled synthetic demo feed so PAPER/SHADOW are demonstrable.
        synthetic_demo_feed=isinstance(adapter, SimBrokerAdapter)
        and settings.mode in (Mode.PAPER, Mode.SHADOW, Mode.RESEARCH),
    )
    orchestrator.register_agents(
        [discovery, risk, execution, exposure, sessions, calendar,
         consensus_engine, supervisor, *swarm]
    )
    audit = SelfAuditAgent(ledger, risk_authority=risk, clock=clock)
    attribution = AttributionAgent(ledger, clock=clock)

    return Platform(
        settings=settings, profile=profile, ledger=ledger, adapter=adapter,
        discovery=discovery, orchestrator=orchestrator, risk=risk,
        execution=execution, attribution=attribution, audit=audit,
        calendar=calendar, clock=clock,
    )
