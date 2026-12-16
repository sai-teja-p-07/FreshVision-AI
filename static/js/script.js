document.addEventListener('DOMContentLoaded', () => {
  const dropzone = document.getElementById('fv-dropzone')
  const fileInput = document.getElementById('fv-image-input')
  const previewContainer = document.getElementById('fv-preview-container')
  const previewImage = document.getElementById('fv-preview-image')
  const fileMeta = document.getElementById('fv-file-meta')
  const clientError = document.getElementById('fv-client-error')
  const submitBtn = document.getElementById('fv-submit-btn')
  const uploadForm = document.getElementById('fv-upload-form')

  const MAX_BYTES = 10 * 1024 * 1024
  const ALLOWED_EXTS = ['jpg', 'jpeg', 'png']

  function showError(msg) {
    if (!clientError) return
    clientError.textContent = msg
    clientError.classList.remove('d-none')
  }

  function clearError() {
    if (!clientError) return
    clientError.textContent = ''
    clientError.classList.add('d-none')
  }

  function validateAndPreview(file) {
    clearError()
    if (!file) return false

    const ext = (file.name.split('.').pop() || '').toLowerCase()
    if (!ALLOWED_EXTS.includes(ext)) {
      showError('Invalid file type. Please select a JPG, JPEG, or PNG image.')
      if (fileInput) fileInput.value = ''
      if (previewContainer) previewContainer.classList.add('d-none')
      return false
    }

    if (file.size > MAX_BYTES) {
      showError('File exceeds the maximum allowed size of 10 MB.')
      if (fileInput) fileInput.value = ''
      if (previewContainer) previewContainer.classList.add('d-none')
      return false
    }

    const reader = new FileReader()
    reader.onload = (e) => {
      if (previewImage) previewImage.src = e.target.result
      if (fileMeta) {
        const kb = (file.size / 1024).toFixed(1)
        fileMeta.textContent = `${file.name} (${kb} KB)`
      }
      if (previewContainer) previewContainer.classList.remove('d-none')
      if (submitBtn) submitBtn.disabled = false
    }
    reader.readAsDataURL(file)
    return true
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener('click', (e) => {
      if (e.target.tagName !== 'BUTTON' && e.target.tagName !== 'INPUT') {
        fileInput.click()
      }
    })

    const browseBtn = document.getElementById('fv-browse-btn')
    if (browseBtn) {
      browseBtn.addEventListener('click', (e) => {
        e.stopPropagation()
        fileInput.click()
      })
    }

    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault()
      dropzone.classList.add('is-dragover')
    })

    dropzone.addEventListener('dragleave', () => {
      dropzone.classList.remove('is-dragover')
    })

    dropzone.addEventListener('drop', (e) => {
      e.preventDefault()
      dropzone.classList.remove('is-dragover')
      const files = e.dataTransfer?.files
      if (files && files.length > 0) {
        const dt = new DataTransfer()
        dt.items.add(files[0])
        fileInput.files = dt.files
        validateAndPreview(files[0])
      }
    })

    fileInput.addEventListener('change', () => {
      const file = fileInput.files?.[0]
      validateAndPreview(file)
    })
  }

  if (uploadForm && submitBtn) {
    const defaultBtnHtml = submitBtn.innerHTML
    window.addEventListener('pageshow', () => {
      submitBtn.disabled = false
      submitBtn.innerHTML = defaultBtnHtml
    })

    uploadForm.addEventListener('submit', (e) => {
      const file = fileInput?.files?.[0]
      if (!file) {
        e.preventDefault()
        showError('Please upload a JPG, JPEG, or PNG image before analyzing.')
        return
      }
      submitBtn.disabled = true
      submitBtn.innerHTML =
        '<span class="spinner-border spinner-border-sm me-2" role="status"></span>Analyzing Image...'
    })
  }
})
