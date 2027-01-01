export function issueError(code, params) {
  const error = new Error(code);
  error.issue = params ? { code, params } : { code };
  return error;
}
