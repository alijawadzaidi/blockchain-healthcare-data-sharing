// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

// Demo contract for the proposed design: patient consent, role-based access, audit logging.
// Encrypted records live off-chain; only a hash/reference is stored here.
contract HealthDataSharing {
    enum Role { None, Patient, Hospital, Researcher }

    struct Record { address patient; address hospital; bytes32 dataHash; bool exists; }

    address public admin;
    mapping(address => Role) public roles;
    mapping(uint256 => Record) public records;
    mapping(uint256 => mapping(address => bool)) public consent; // recordId => researcher => allowed
    uint256 public recordCount;
    uint256 public auditCount;

    mapping(uint256 => bytes32) public updateHash; // federated-learning model updates (hash only)
    uint256 public updateCount;
    event UpdateAnchored(uint256 indexed updateId, address indexed hospital, bytes32 dataHash);

    event RoleSet(address indexed account, Role role);
    event RecordRegistered(uint256 indexed recordId, address indexed patient, address indexed hospital, bytes32 dataHash);
    event ConsentChanged(uint256 indexed recordId, address indexed patient, address indexed researcher, bool allowed);
    event AccessLogged(uint256 indexed auditId, uint256 indexed recordId, address indexed requester, bool granted);

    constructor() { admin = msg.sender; }

    function setRole(address account, Role role) external {
        require(msg.sender == admin, "only admin");
        roles[account] = role;
        emit RoleSet(account, role);
    }

    function registerRecord(address patient, bytes32 dataHash) external returns (uint256 id) {
        require(roles[msg.sender] == Role.Hospital, "only hospital");
        require(roles[patient] == Role.Patient, "unknown patient");
        id = ++recordCount;
        records[id] = Record(patient, msg.sender, dataHash, true);
        emit RecordRegistered(id, patient, msg.sender, dataHash);
    }

    function setConsent(uint256 recordId, address researcher, bool allowed) external {
        require(records[recordId].exists, "no record");
        require(records[recordId].patient == msg.sender, "only the patient");
        require(roles[researcher] == Role.Researcher, "not a researcher");
        consent[recordId][researcher] = allowed;
        emit ConsentChanged(recordId, msg.sender, researcher, allowed);
    }

    // Every request is logged, whether granted or denied.
    function requestAccess(uint256 recordId) external returns (bool granted) {
        granted = records[recordId].exists
            && roles[msg.sender] == Role.Researcher
            && consent[recordId][msg.sender];
        emit AccessLogged(++auditCount, recordId, msg.sender, granted);
    }

    function isAccessGranted(uint256 recordId, address who) external view returns (bool) {
        return records[recordId].exists && roles[who] == Role.Researcher && consent[recordId][who];
    }

    // Federated learning: a hospital anchors the hash of an encrypted model update on-chain.
    function anchorUpdate(bytes32 dataHash) external returns (uint256 id) {
        require(roles[msg.sender] == Role.Hospital, "only hospital");
        id = ++updateCount;
        updateHash[id] = dataHash;
        emit UpdateAnchored(id, msg.sender, dataHash);
    }
}
