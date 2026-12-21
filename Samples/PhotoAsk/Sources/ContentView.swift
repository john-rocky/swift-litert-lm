import PhotosUI
import SwiftUI
import UIKit

@MainActor
struct ContentView: View {
    @ObservedObject var model: PhotoAskModel
    @State private var pickerItem: PhotosPickerItem?
    @FocusState private var questionFocused: Bool
    private static let bottomID = "bottom"

    private var showsAnswer: Bool {
        !model.answer.isEmpty || model.state == .answering || model.finished
    }

    var body: some View {
        GeometryReader { geometry in
            ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Text(model.config?.title ?? "PhotoAsk")
                        .font(.largeTitle.bold())
                        .accessibilityAddTraits(.isHeader)

                    // The photo shrinks while an answer is on screen, so the photo and the
                    // answer fit on one screen together (useful when recording a demo).
                    photoArea(maxHeight: geometry.size.height * (showsAnswer ? 0.25 : 0.4))
                    prompts
                    questionField
                    controls
                    status
                    if let message = model.message {
                        errorBanner(message)
                    }
                    if showsAnswer {
                        answerCard
                    }
                    if !model.speed.isEmpty {
                        Text(model.speed)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    Color.clear.frame(height: 1).id(Self.bottomID)
                }
                .frame(maxWidth: 680)
                .padding()
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(Color(uiColor: .systemGroupedBackground))
            // Keep the newest answer text in view while it streams in.
            .onChange(of: model.answer) { _ in
                proxy.scrollTo(Self.bottomID, anchor: .bottom)
            }
            .onChange(of: model.finished) { _ in
                withAnimation { proxy.scrollTo(Self.bottomID, anchor: .bottom) }
            }
            }
        }
        .task(id: pickerItem) {
            await model.attachPhoto(pickerItem)
        }
    }

    private func photoArea(maxHeight: CGFloat) -> some View {
        VStack(spacing: 12) {
            if let photo = model.photo {
                Image(uiImage: photo.preview)
                    .resizable()
                    .scaledToFit()
                    .frame(maxHeight: maxHeight)
                    .frame(maxWidth: .infinity)
                    .accessibilityLabel("Selected photo")

                HStack {
                    Spacer()
                    PhotosPicker(selection: $pickerItem, matching: .images) {
                        Label("Change", systemImage: "photo")
                            .font(.body)
                    }
                }
            } else {
                PhotosPicker(selection: $pickerItem, matching: .images) {
                    VStack(spacing: 12) {
                        Image(systemName: "photo.on.rectangle")
                            .font(.largeTitle)
                        Text("Choose photo")
                            .font(.title3.weight(.semibold))
                    }
                    .frame(maxWidth: .infinity, minHeight: min(maxHeight, 200))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(Color.accentColor)
            }
            if model.preparingPhoto {
                ProgressView("Preparing photo…")
            }
        }
        .padding(12)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16))
        .disabled(model.state == .answering || model.preparingPhoto)
    }

    private var prompts: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(Array((model.config?.prompts ?? []).enumerated()), id: \.offset) { index, prompt in
                    let selected = model.selectedChip == index
                    Button {
                        model.selectChip(index)
                    } label: {
                        Text(prompt.label)
                            .font(.body.weight(.medium))
                            .fixedSize(horizontal: true, vertical: false)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .foregroundStyle(selected ? Color.white : Color.primary)
                            .background(
                                selected ? Color.accentColor : Color(uiColor: .secondarySystemGroupedBackground),
                                in: Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
        }
        .disabled(model.state == .answering)
    }

    private var questionField: some View {
        TextField("Ask about this photo", text: $model.question, axis: .vertical)
            .font(.body)
            .lineLimit(2...5)
            .padding(12)
            .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 12))
            .focused($questionFocused)
            .disabled(model.state == .answering)
    }

    private var controls: some View {
        Group {
            if model.state == .answering {
                Button {
                    model.stop()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                        .frame(maxWidth: .infinity)
                }
                .tint(.red)
                .disabled(model.stopRequested)
            } else {
                Button {
                    questionFocused = false
                    Task { await model.ask() }
                } label: {
                    Label("Ask", systemImage: "sparkles")
                        .frame(maxWidth: .infinity)
                }
                .disabled(!model.canAsk)
            }
        }
        .font(.headline)
        .buttonStyle(.borderedProminent)
        .controlSize(.large)
    }

    @ViewBuilder
    private var status: some View {
        switch model.state {
        case .idle:
            Text("Waiting to load the model…")
                .foregroundStyle(.secondary)
        case .downloading(let fraction):
            VStack(alignment: .leading, spacing: 8) {
                Text("Downloading the model… \(Int(fraction * 100))%")
                ProgressView(value: fraction)
            }
            .foregroundStyle(.secondary)
        case .loading:
            ProgressView("Loading the model…")
        case .ready:
            Label("Ready", systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
        case .answering:
            ProgressView(model.stopRequested ? "Stopping…" : "Answering…")
        case .failed:
            Text("Model unavailable")
                .foregroundStyle(.secondary)
        }
    }

    private func errorBanner(_ message: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(message)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            // Retry reloads the model, so it is offered only when the model failed,
            // not for a missing photo or question.
            if case .failed = model.state {
                Button("Retry") {
                    Task { await model.loadModel() }
                }
                .buttonStyle(.bordered)
                .disabled(!model.canRetry)
            }
        }
        .font(.body)
        .foregroundStyle(.red)
        .padding(14)
        .background(Color.red.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
    }

    private var answerCard: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text("Answer")
                    .font(.title2.bold())
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                Button {
                    model.copyAnswer()
                } label: {
                    Label(model.copied ? "Copied" : "Copy",
                          systemImage: model.copied ? "checkmark" : "doc.on.doc")
                        .font(.body)
                }
                .disabled(model.answer.isEmpty)
            }

            if model.finished && model.answerStyle != .text {
                VStack(alignment: .leading, spacing: 14) {
                    ForEach(model.rows) { row in
                        HStack(alignment: .top, spacing: 12) {
                            if model.answerStyle == .checklist {
                                Button {
                                    model.toggleRow(row.id)
                                } label: {
                                    Image(systemName: row.checked ? "checkmark.square.fill" : "square")
                                        .font(.title2)
                                        .frame(minWidth: 30, minHeight: 30)
                                }
                                .buttonStyle(.plain)
                                .foregroundStyle(Color.accentColor)
                                .accessibilityLabel(row.text)
                                .accessibilityValue(row.checked ? "Checked" : "Unchecked")
                            }
                            Text(row.text)
                                .font(.title3)
                                .strikethrough(row.checked)
                                .foregroundStyle(row.checked ? Color.secondary : Color.primary)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
            } else {
                Text(model.answer)
                    .font(.title3)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16))
    }
}
