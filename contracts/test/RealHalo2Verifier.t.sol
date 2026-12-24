// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

import {Test, console2} from "forge-std/Test.sol";
import {Halo2Verifier} from "../src/MraftVerifier.sol";

contract RealHalo2VerifierTest is Test {
    Halo2Verifier internal verifier;

    function setUp() public {
        verifier = new Halo2Verifier();
    }

    function test_VerifyRealMraftHalo2ProofAndMeasureGas() public view {
        string memory rawHex = vm.readFile("test/fixtures/halo2_calldata.hex");
        bytes memory callData = vm.parseBytes(rawHex);

        uint256 gasBefore = gasleft();
        (bool ok, bytes memory ret) = address(verifier).staticcall(callData);
        uint256 gasUsed = gasBefore - gasleft();

        assertTrue(ok, "Halo2Verifier staticcall reverted");
        bool verified = abi.decode(ret, (bool));
        assertTrue(verified, "Halo2Verifier returned false for valid proof");

        console2.log("REAL_HALO2_VERIFY_GAS:", gasUsed);
    }

    function test_RejectTamperedHalo2Proof() public view {
        string memory rawHex = vm.readFile("test/fixtures/halo2_calldata.hex");
        bytes memory callData = vm.parseBytes(rawHex);

        // Flip a byte inside the proof body (offset 0x100, past selector & ABI offsets/lengths)
        callData[0x100] = bytes1(uint8(callData[0x100]) ^ 0x01);

        (bool ok, bytes memory ret) = address(verifier).staticcall(callData);
        if (ok) {
            bool verified = abi.decode(ret, (bool));
            assertFalse(verified, "tampered proof must not verify");
        }
    }
}
