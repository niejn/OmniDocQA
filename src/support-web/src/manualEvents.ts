export const severity = { Warning: '警告', Info: '信息', Informational: '信息', Critical: '严重', Error: '错误', Resolved: '已解决' }

// A manual page can contain several events. Both cards and excerpts use the
// same header boundaries so a reference to another code cannot split a record.
export function eventRecords(body: string) {
  const headers = Array.from(body.matchAll(/(?<![\w.])(\d+\.\d+)\s+(Warning|Informational|Info|Critical|Error|Resolved)\b/gi))
  return headers.map((header, i) => {
    const start = header.index!
    const level = (header[2][0].toUpperCase() + header[2].slice(1).toLowerCase()) as keyof typeof severity
    const text = body.slice(start, headers[i + 1]?.index)
    return { code: header[1], level, start, text, details: text.slice(header[0].length).trim() }
  })
}
