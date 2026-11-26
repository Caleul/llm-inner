import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { exit } from 'node:process';
import ts from 'typescript';

export class LineRules {
  static readonly MAX_LINES = 99;

  static check(path: string): string[] {
    const text = readFileSync(path, 'utf8');
    const lines = text.split('\n');
    const count = text.endsWith('\n') ? lines.length - 1 : lines.length;
    const problems =
      count > LineRules.MAX_LINES ? [`${path}: ${count} lines (max ${LineRules.MAX_LINES})`] : [];
    const source = ts.createSourceFile(path, text, ts.ScriptTarget.Latest, true);
    const visit = (node: ts.Node): void => {
      if (node.kind === ts.SyntaxKind.SemicolonToken && !ts.isForStatement(node.parent)) {
        const end = node.getEnd();
        const lineEnd = text.indexOf('\n', end);
        const rest = text.slice(end, lineEnd < 0 ? text.length : lineEnd);
        if (rest.trim() !== '') {
          const { line } = source.getLineAndCharacterOfPosition(end);
          problems.push(`${path}:${line + 1}: content after ';' must go to its own line`);
        }
      }
      node.getChildren(source).forEach(visit);
    };
    visit(source);
    return problems;
  }

  static files(directory: string): string[] {
    return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) {
        return LineRules.files(path);
      }
      return path.endsWith('.ts') ? [path] : [];
    });
  }
}

if (import.meta.main) {
  const problems = ['src', 'test'].flatMap(LineRules.files).flatMap(LineRules.check);
  for (const problem of problems) {
    process.stderr.write(`${problem}\n`);
  }
  process.stdout.write(`line rules: ${problems.length} problem(s)\n`);
  exit(problems.length > 0 ? 1 : 0);
}
