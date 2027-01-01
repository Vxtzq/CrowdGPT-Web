// Browsers cache static/ by the ?v= in index.html. Without a new build number a returning visitor
// gets the new page with the old scripts. Usage: node tests/check_build.js <base commit>
'use strict'
const { execFileSync } = require('node:child_process')
const git = (...args) => execFileSync('git', args, { encoding: 'utf8' })
const build = html => html.match(/\?v=([\w-]+)/)?.[1]

const base = git('merge-base', process.argv[2], 'HEAD').trim()
const changed = git('diff', '--name-only', base, 'HEAD', '--', 'static/*.js', 'static/train.css').trim()
const before = build(git('show', `${base}:index.html`))
const after = build(git('show', 'HEAD:index.html'))
if (changed && before === after) {
  console.error(`These files changed but the build is still ${after}. Raise it in index.html and static/i18n.js.\n${changed}`)
  process.exit(1)
}
console.log(changed ? `Build ${before} -> ${after}` : 'No cached file changed')
