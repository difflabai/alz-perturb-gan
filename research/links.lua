-- Keep Markdown paths usable on GitHub and resolve the same links on Pages.
function Link(el)
  local url = el.target
  if url:match("^docs/") then
    el.target = url:sub(6)
  elseif not url:match("^%a[%w+.-]*:") and not url:match("^#") then
    el.target = os.getenv("DIFFLAB_REPO_URL") .. "/blob/main/" .. url
  end
  return el
end
