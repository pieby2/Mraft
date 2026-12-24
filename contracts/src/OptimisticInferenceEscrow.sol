// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

interface IInferenceVerifier {
    function verifyProof(bytes calldata proof, uint256[] calldata instances) external view returns (bool);
}

/// @title OptimisticInferenceEscrow
/// @notice Minimal commit-reveal optimistic inference escrow with bond slashing.
/// @dev Pairs with an EZKL-generated Solidity verifier (plugged in via IInferenceVerifier).
///      Executor commits keccak256(abi.encode(output, salt)) with bond B >= minBond, reveals
///      during the reveal window, and either settles cleanly after challengeWindow or gets
///      slashed if a valid fraud proof verifies a contradicting output.
contract OptimisticInferenceEscrow {
    enum State {
        None,
        Committed,
        Revealed,
        Finalized,
        Slashed
    }

    struct Job {
        address executor;
        bytes32 inputHash;
        bytes32 outputCommitment;
        bytes32 revealedOutputHash;
        uint256 bond;
        uint64 revealDeadline;
        uint64 challengeDeadline;
        State state;
    }

    IInferenceVerifier public immutable verifier;
    uint256 public immutable minBond;
    uint64 public immutable revealWindow;
    uint64 public immutable challengeWindow;

    mapping(bytes32 => Job) public jobs;

    event Committed(
        bytes32 indexed jobId, address indexed executor, bytes32 inputHash, bytes32 commitment, uint256 bond
    );
    event Revealed(bytes32 indexed jobId, bytes32 outputHash, uint64 challengeDeadline);
    event Finalized(bytes32 indexed jobId, address indexed executor, uint256 bondReturned);
    event Slashed(bytes32 indexed jobId, address indexed challenger, uint256 bondAwarded);

    error InvalidState();
    error InsufficientBond();
    error WindowExpired();
    error WindowActive();
    error InvalidReveal();
    error NotExecutor();
    error TransferFailed();
    error InvalidProof();

    constructor(address _verifier, uint256 _minBond, uint64 _revealWindow, uint64 _challengeWindow) {
        verifier = IInferenceVerifier(_verifier);
        minBond = _minBond;
        revealWindow = _revealWindow;
        challengeWindow = _challengeWindow;
    }

    function commit(bytes32 jobId, bytes32 inputHash, bytes32 outputCommitment) external payable {
        if (jobs[jobId].state != State.None) revert InvalidState();
        if (msg.value < minBond) revert InsufficientBond();

        jobs[jobId] = Job({
            executor: msg.sender,
            inputHash: inputHash,
            outputCommitment: outputCommitment,
            revealedOutputHash: bytes32(0),
            bond: msg.value,
            revealDeadline: uint64(block.number) + revealWindow,
            challengeDeadline: 0,
            state: State.Committed
        });

        emit Committed(jobId, msg.sender, inputHash, outputCommitment, msg.value);
    }

    function reveal(bytes32 jobId, bytes calldata output, bytes32 salt) external {
        Job storage job = jobs[jobId];
        if (job.state != State.Committed) revert InvalidState();
        if (msg.sender != job.executor) revert NotExecutor();
        if (block.number > job.revealDeadline) revert WindowExpired();
        if (keccak256(abi.encode(output, salt)) != job.outputCommitment) revert InvalidReveal();

        job.revealedOutputHash = keccak256(output);
        job.challengeDeadline = uint64(block.number) + challengeWindow;
        job.state = State.Revealed;

        emit Revealed(jobId, job.revealedOutputHash, job.challengeDeadline);
    }

    function finalize(bytes32 jobId) external {
        Job storage job = jobs[jobId];
        if (job.state != State.Revealed) revert InvalidState();
        if (block.number <= job.challengeDeadline) revert WindowActive();

        uint256 bond = job.bond;
        address executor = job.executor;
        job.bond = 0;
        job.state = State.Finalized;

        (bool ok,) = payable(executor).call{value: bond}("");
        if (!ok) revert TransferFailed();

        emit Finalized(jobId, executor, bond);
    }

    /// @notice Slash the executor if a verifier-checked proof establishes a different output hash.
    /// @dev `instances[0]` is expected to carry the proved output hash in this minimal interface.
    function challenge(bytes32 jobId, bytes calldata proof, uint256[] calldata instances) external {
        Job storage job = jobs[jobId];
        if (job.state != State.Revealed) revert InvalidState();
        if (block.number > job.challengeDeadline) revert WindowExpired();
        if (instances.length == 0) revert InvalidProof();
        if (bytes32(instances[0]) == job.revealedOutputHash) revert InvalidProof();
        if (!verifier.verifyProof(proof, instances)) revert InvalidProof();

        uint256 bond = job.bond;
        job.bond = 0;
        job.state = State.Slashed;

        (bool ok,) = payable(msg.sender).call{value: bond}("");
        if (!ok) revert TransferFailed();

        emit Slashed(jobId, msg.sender, bond);
    }
}
