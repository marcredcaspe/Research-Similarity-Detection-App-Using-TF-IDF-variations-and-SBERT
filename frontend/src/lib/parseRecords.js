/*
 * Parse pasted study records into rows the bulk importer can send.
 *
 * One input shape is accepted, the one that is easiest to produce by copying
 * from a manuscript or PDF:
 *
 *     Title of the first study
 *     2026                          <- optional: the year, on a line of its own
 *     The abstract, on one or more lines. Commas, quotes and other
 *     punctuation need no special handling.
 *
 *     Title of the second study
 *     The abstract of the second study ...
 *
 * Each study is a title on its first line, an optional four-digit year on the
 * second line, then the abstract; a blank line separates studies.
 */

export const MIN_TITLE = 10
export const MIN_ABSTRACT = 50

const YEAR_LINE = /^\s*(\d{4})\s*$/

function parseYear(value) {
  const year = Number.parseInt(String(value ?? '').trim(), 10)
  return Number.isInteger(year) && year >= 1900 && year <= 2200 ? year : null
}

function parseBlocks(text) {
  return text
    .split(/\r?\n\s*\r?\n/)
    .map((block) => block.trim())
    .filter(Boolean)
    .map((block) => {
      const [first, ...rest] = block.split(/\r?\n/)
      // A line holding only a four-digit year, right under the title, is the year.
      let publication_year = null
      if (rest.length && YEAR_LINE.test(rest[0])) {
        publication_year = parseYear(rest[0])
        rest.shift()
      }
      return {
        title: first.trim(),
        abstract: rest.join(' ').replace(/\s+/g, ' ').trim(),
        publication_year,
      }
    })
}

/*
 * Returns { format, rows }, each row carrying its own validation state so the
 * preview can show what will happen before anything is sent.
 */
export function parseRecords(text) {
  const source = String(text ?? '').replace(/^﻿/, '').trim()
  if (!source) return { format: 'empty', rows: [] }

  const seen = new Map()
  const rows = parseBlocks(source).map((record, index) => {
    const problems = []
    const key = record.title.toLowerCase().replace(/\s+/g, ' ')

    if (record.title.length < MIN_TITLE) {
      problems.push(`Title is shorter than ${MIN_TITLE} characters.`)
    }
    if (record.abstract.length < MIN_ABSTRACT) {
      problems.push(`Abstract is shorter than ${MIN_ABSTRACT} characters.`)
    }
    if (key && seen.has(key)) {
      problems.push(`Same title as row ${seen.get(key)}.`)
    } else if (key) {
      seen.set(key, index + 1)
    }

    return { ...record, row: index + 1, problems }
  })

  return { format: 'blocks', rows }
}
