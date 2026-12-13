#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { EvalVarianceError } from './dataset.js';
import { runCli } from './cli.js';

process.exitCode = runCli(process.argv.slice(2), {
  read: (path) => {
    try {
      return readFileSync(path === '-' ? 0 : path, 'utf8');
    } catch (error) {
      throw new EvalVarianceError('unreadable_file', `Could not read ${JSON.stringify(path)} (${(error as Error).message}). Check the path, or pass "-" to read standard input.`);
    }
  },
  stdout: (text) => process.stdout.write(text),
  stderr: (text) => process.stderr.write(text),
});
