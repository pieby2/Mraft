// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Test} from "forge-std/Test.sol";
import {IInferenceVerifier, OptimisticInferenceEscrow} from "../src/OptimisticInferenceEscrow.sol";

contract MockVerifier is IInferenceVerifier {
    bool public accept = true;

    function setAccept(bool _accept) external {
        accept = _accept;
    }

    function verifyProof(bytes calldata, uint256[] calldata) external view returns (bool) {
        return accept;
    }
}

contract VerifierAndEscrowTest is Test {
    OptimisticInferenceEscrow internal escrow;
    MockVerifier internal verifier;

    address internal constant EXECUTOR = address(0xE1);
    address internal constant CHALLENGER = address(0xC1);
    uint256 internal constant MIN_BOND = 0.5 ether;

    function setUp() public {
        verifier = new MockVerifier();
        escrow = new OptimisticInferenceEscrow(address(verifier), MIN_BOND, 10, 20);
        vm.deal(EXECUTOR, 5 ether);
        vm.deal(CHALLENGER, 1 ether);
    }

    function test_CommitRevealFinalizeHappyPath() public {
        bytes32 jobId = keccak256("job-1");
        bytes memory output = abi.encode(uint256(1)); // e.g., HOLD
        bytes32 salt = keccak256("salt-1");
        bytes32 commitment = keccak256(abi.encode(output, salt));

        vm.prank(EXECUTOR);
        escrow.commit{value: MIN_BOND}(jobId, keccak256("input-1"), commitment);
        assertEq(address(escrow).balance, MIN_BOND);

        vm.prank(EXECUTOR);
        escrow.reveal(jobId, output, salt);

        vm.expectRevert(OptimisticInferenceEscrow.WindowActive.selector);
        escrow.finalize(jobId);

        vm.roll(block.number + 21);
        uint256 balBefore = EXECUTOR.balance;
        escrow.finalize(jobId);

        assertEq(EXECUTOR.balance, balBefore + MIN_BOND);
        assertEq(address(escrow).balance, 0);
    }

    function test_ChallengeSlashesExecutorOnContradictingProof() public {
        bytes32 jobId = keccak256("job-2");
        bytes memory wrongOutput = abi.encode(uint256(0)); // BUY
        bytes32 salt = keccak256("salt-2");
        bytes32 commitment = keccak256(abi.encode(wrongOutput, salt));

        vm.prank(EXECUTOR);
        escrow.commit{value: MIN_BOND}(jobId, keccak256("input-2"), commitment);
        vm.prank(EXECUTOR);
        escrow.reveal(jobId, wrongOutput, salt);

        uint256[] memory instances = new uint256[](1);
        instances[0] = uint256(keccak256(abi.encode(uint256(2)))); // SELL != BUY

        uint256 cBefore = CHALLENGER.balance;
        vm.prank(CHALLENGER);
        escrow.challenge(jobId, hex"deadbeef", instances);

        assertEq(CHALLENGER.balance, cBefore + MIN_BOND);
        assertEq(address(escrow).balance, 0);

        vm.roll(block.number + 25);
        vm.expectRevert(OptimisticInferenceEscrow.InvalidState.selector);
        escrow.finalize(jobId);
    }

    function test_ChallengeRevertsIfSameOutputOrInvalidProof() public {
        bytes32 jobId = keccak256("job-3");
        bytes memory output = abi.encode(uint256(1));
        bytes32 salt = keccak256("salt-3");
        bytes32 commitment = keccak256(abi.encode(output, salt));

        vm.prank(EXECUTOR);
        escrow.commit{value: MIN_BOND}(jobId, keccak256("input-3"), commitment);
        vm.prank(EXECUTOR);
        escrow.reveal(jobId, output, salt);

        uint256[] memory sameInstances = new uint256[](1);
        sameInstances[0] = uint256(keccak256(output));
        vm.prank(CHALLENGER);
        vm.expectRevert(OptimisticInferenceEscrow.InvalidProof.selector);
        escrow.challenge(jobId, hex"01", sameInstances);

        verifier.setAccept(false);
        uint256[] memory diffInstances = new uint256[](1);
        diffInstances[0] = uint256(keccak256(abi.encode(uint256(2))));
        vm.prank(CHALLENGER);
        vm.expectRevert(OptimisticInferenceEscrow.InvalidProof.selector);
        escrow.challenge(jobId, hex"01", diffInstances);
    }
}
