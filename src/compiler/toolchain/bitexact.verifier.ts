import {
  BenchmarkReport,
  BitExactMismatch,
  BitExactResult,
} from '../../runtime/dtos/benchmark-report.dto';

export class BitExactVerifier {
  static verify(baseline: BenchmarkReport, candidate: BenchmarkReport): BitExactResult {
    const candidateByName = new Map(candidate.prompts.map((entry) => [entry.name, entry]));
    const mismatches: BitExactMismatch[] = [];
    let matched = 0;

    for (const expected of baseline.prompts) {
      const actual = candidateByName.get(expected.name);
      if (!actual || actual.tokenHash.toLowerCase() !== expected.tokenHash.toLowerCase()) {
        mismatches.push({
          promptName: expected.name,
          expectedHash: expected.tokenHash,
          actualHash: actual ? actual.tokenHash : null,
        });
        continue;
      }
      matched += 1;
    }

    return {
      exact: mismatches.length === 0 && baseline.prompts.length > 0,
      matched,
      total: baseline.prompts.length,
      mismatches,
    };
  }
}
