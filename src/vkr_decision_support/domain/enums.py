"""Shared enumerations for target data schemas."""

from enum import Enum, IntEnum


class NodeType(str, Enum):
    ACCOUNT = "account"
    HOST = "host"
    SERVICE = "service"
    SEGMENT = "segment"
    IOC = "ioc"
    DATA_ASSET = "data_asset"


class EdgeType(str, Enum):
    ACCOUNT_HAS_ACCESS_TO_HOST = "account_has_access_to_host"
    ACCOUNT_LOGGED_INTO_HOST = "account_logged_into_host"
    HOST_COMMUNICATES_WITH_HOST = "host_communicates_with_host"
    HOST_SUPPORTS_SERVICE = "host_supports_service"
    SERVICE_DEPENDS_ON_SERVICE = "service_depends_on_service"
    HOST_BELONGS_TO_SEGMENT = "host_belongs_to_segment"
    HOST_CONNECTED_TO_IOC = "host_connected_to_ioc"
    HOST_CONTAINS_DATA_ASSET = "host_contains_data_asset"
    ACCOUNT_CAN_ACCESS_SERVICE = "account_can_access_service"
    POSSIBLE_ATTACK_TRANSITION = "possible_attack_transition"


class AccessLevel(IntEnum):
    NO_ACCESS = 0
    USER = 1
    PRIVILEGED = 2
    PERSISTENT = 3


class Actor(str, Enum):
    DEFENDER = "defender"
    ATTACKER = "attacker"


class SafetyStatus(str, Enum):
    ALLOWED_AUTO = "allowed_auto"
    REQUIRES_APPROVAL = "requires_approval"
    BLOCKED = "blocked"


class ActionEffectType(str, Enum):
    GRAPH_EFFECT = "graph_effect"
    TRANSITION_EFFECT = "transition_effect"
    OBSERVATION_EFFECT = "observation_effect"
    STATE_EFFECT = "state_effect"
    COST_EFFECT = "cost_effect"
    SAFETY_EFFECT = "safety_effect"


class Criticality(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ObservationType(str, Enum):
    PHISHING_REPORTED = "phishing_reported"
    CREDENTIAL_USE_ANOMALY = "credential_use_anomaly"
    ANOMALOUS_LOGIN = "anomalous_login"
    MULTIPLE_HOST_LOGINS = "multiple_host_logins"
    HOST_TO_HOST_ANOMALY = "host_to_host_anomaly"
    SUSPICIOUS_PROCESS = "suspicious_process"
    IOC_CONTACT = "ioc_contact"
    MALICIOUS_IOC_CONFIRMED = "malicious_ioc_confirmed"
    MALWARE_DETECTED = "malware_detected"
    C2_BEACON = "c2_beacon"
    PRIVILEGE_ESCALATION_SIGNAL = "privilege_escalation_signal"
    DATA_ACCESS_ANOMALY = "data_access_anomaly"
    EXFILTRATION_SIGNAL = "exfiltration_signal"
    NO_ALERT = "no_alert"
    MANUAL_EVIDENCE = "manual_evidence"
